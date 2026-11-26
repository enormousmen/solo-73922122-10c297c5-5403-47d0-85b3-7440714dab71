# 产线缺陷分类器 · 双工作者混合精度训练台

Flask + NumPy 实现的 CPU 二分类器（逻辑回归），模拟两个训练工作者分担同一批样本、
以 FP16 梯度缩放做混合精度训练的完整流程，含溢出减半重试与迟到梯度拒收演示。

## 一、需求与实现对照

| 需求 | 实现位置 |
| --- | --- |
| 两个训练工作者分担同一批样本、两路等量 | `app/trainer.py` 构造时把 48 个样本切成 24 + 24 两个分片 |
| Flask + NumPy 训练页，内置 CPU 二分类器 | `app/web.py`、`app/classifier.py`（逻辑回归 + BCE，仅依赖 NumPy） |
| 网页可设缩放倍数、单步训练 | 页面「参数设置」「训练控制」；`POST /api/config/scale`、`POST /api/train/step` |
| 可暂扣一路首次算出的梯度 | `hold_worker=0/1`，状态机进入 `held`，等待 `/api/train/release` 放行 |
| 各路平均梯度 × 本轮倍数后转 FP16 | `classifier.scale_to_fp16()`（`np.float16`，超 65504 即 inf） |
| 两份同轮结果都有限，才 FP32 还原、求平均、一次 SGD | `Trainer._apply_update()`：逐路 unscale → 两路平均 → `w ← w − lr·g` |
| **SGD 提交是全有限才落盘的原子操作** | `Trainer._apply_update()` + `classifier.evaluate_candidate()`：先算候选 w/b，只有权重、偏置、48 个样本的线性分数、平均 BCE 全部是 float64 有限值，才同时提交 w/b/step |
| **中间乘积/求和溢出但最终值可表示时仍提交** | `classifier.sgd_candidate()` / `_linear_scores()` / `_mean_bce()` 用 `Decimal`（50 位）精确计算，不依赖平台相关的 `longdouble` |
| **最终值超限 → 报告原因，保留原 w/b/步数/损失** | `last_action.type = invalid_update`，附 `reason_code`（`weights` / `linear_scores` / `loss`）、中文原因与超限明细；`w/b/step` 不变 |
| **此类失败不触发减半重算** | `_resolve_attempt()` 只在 FP16 溢出时减半；`invalid_update` 直接结束本步（`_fail_invalid_update()`），此前因 FP16 溢出减半的倍数继续保留 |
| 任一路溢出 → 倍数减半，原权重重算同一批，不等暂扣路 | `Trainer._resolve_attempt()` + 重试轮 `_compute_attempt()`；重算只基于当前冻结的原权重 |
| 迟到的首轮梯度不能参与更新 | `/api/train/late`：尝试号与当前轮不一致即判过期，返回 `late_rejected`，不触碰权重 |
| 重试仍溢出 → 报失败，权重和步数照旧 | 第二轮仍溢出时 `_fail_step()`：仅记录失败与减半后的倍数，`w/b/step` 完全不变 |
| 网页查看缩放倍数、步数、权重 | 页面「运行状态」卡片实时展示（另有损失、尝试号、各轮 FP16 明细、事件日志） |
| Docker Compose 启动 | `Dockerfile` + `docker-compose.yml`，映射 8000 端口 |

### 训练时序（暂扣模式）

1. `POST /api/train/step {"hold_worker":0}` —— 两路各自用当前权重算分片平均梯度（FP32），
   乘倍数转 FP16；工作者 0 的结果暂扣，页面显示各值与是否有限。
2. `POST /api/train/release` —— 放行首轮：
   - 两路均有限 → FP32 还原 → 平均 → SGD，步数 +1；
   - 任一溢出 → 倍数减半，两路用**原权重**重算同一批（尝试 2），不等待暂扣路，
     工作者 0 的重试梯度继续暂扣。
3. `POST /api/train/late {"attempt_no":1}` —— 首轮梯度此时“迟到”，因尝试号过期被拒收。
4. 再次 `release` —— 放行尝试 2：有限则更新成功；仍溢出则本步失败、权重步数不变。
5. 不暂扣时（`hold_worker=null`）两轮尝试在一次请求内同步收敛。

### SGD 提交校验（学习率过大的保护）

两路梯度都有限、进入 SGD 时，提交前会校验候选状态：

1. 候选 `w' = w − lr·g`、`b' = b − lr·g_b` 用 `Decimal` 精确计算（`lr·g` 中间乘积溢出不影响结果判定）。
2. 依次检查：`w'/b'` 有限 → 每个样本的线性分数 `x·w'+b'` 有限 → 整批平均 BCE 有限。
3. 全部通过：一次性提交 `w/b/step`，`last_action.loss` 与 `/api/state` 的 `loss` 是同一个值。
4. 任一超限：**不提交任何东西**（权重、偏置、步数、损失、缩放倍数都不变），
   `status=invalid_update`，`reason_code` 指明是 `weights`、`linear_scores` 还是 `loss`，
   `details` 给出超限样本数与最大绝对值（超范围数值以字符串给出，保证 JSON 可解析）。
5. 该失败不是 FP16 梯度溢出，**不触发倍数减半重算**；此前因 FP16 溢出已减半的倍数继续生效。

示例：`lr=1.79e308` 时，更新后的权重在 float64 内虽然有限，但 48 个样本中有 29 个的
线性分数达到 `4.31e308`（> 1.797e308），平均 BCE 变成 NaN——现在这一步会被拒绝，
步数保持 0；把学习率调回 0.5 后可立即继续训练。

## 二、启动方式

### Docker Compose（推荐）

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

### 本机直接运行

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_local.sh        # 等价于 flask --app app.web run --host 0.0.0.0 --port 8000
```

## 三、页面操作说明

- **运行状态**：状态机（idle/held）、轮次/尝试号、已完成步数、缩放倍数、学习率、
  当前 BCE 损失、权重 w 与偏置 b。
- **参数设置**：缩放倍数（正数）与学习率；「取演示溢出建议值」会根据当前权重下
  两路梯度幅度，给出一个“首轮必溢出、减半后必有限”的倍数，便于稳定演示。
- **训练控制**：
  - 单步训练（不暂扣）/ 单步并暂扣一路；
  - 放行暂扣梯度、模拟首轮迟到回传（进入尝试 2 后可用）、取消本步；
  - 「一键演示」自动完成：设置建议倍数 → 暂扣开步 → 放行触发溢出减半 →
    迟到首轮被拒 → 放行重试梯度 → SGD 更新；
  - 「演示：学习率过大 → SGD 提交被拒绝」：把学习率设为 `1.79e308` 后单步，
    页面显示拒绝原因，步数与权重不变，随后把学习率调小即可继续；
  - 重置全部状态。
- **各轮尝试明细**：每路每轮的 FP32 平均梯度、乘倍数后的 FP16 值、是否有限。
- **数据集预览**：合成产线样本（温度偏差、振动幅度 → 合格/缺陷）及分片数量。

## 四、API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 训练页 |
| GET | `/api/state` | 完整状态快照（权重、步数、倍数、尝试明细、日志） |
| GET | `/api/dataset` | 数据集预览 |
| GET | `/api/diagnostic` | 两路原始梯度幅度与演示用建议倍数 |
| POST | `/api/train/step` | 单步训练，body `{"hold_worker": null\|0\|1}` |
| POST | `/api/train/release` | 放行暂扣梯度，继续收敛/重试 |
| POST | `/api/train/late` | 模拟迟到回传，body `{"attempt_no":1}`，过期即拒收 |
| POST | `/api/train/cancel` | 取消暂扣中的训练步 |
| POST | `/api/config/scale` | 设置缩放倍数 `{"scale":1024}` |
| POST | `/api/config/lr` | 设置学习率 `{"lr":0.5}` |
| POST | `/api/reset` | 重置权重/步数/倍数 |

## 五、实测记录（本仓库交付前在本机运行）

环境：Python 3.11.2 + Flask 3.1.3 + NumPy 2.4.6（CPU），Linux x86_64。

1. **单元/接口测试**：`python -m unittest discover -s tests` → **31 项全部通过**，
   覆盖等量分片、FP16 溢出阈值、正常更新、溢出减半重试成功、重试仍溢出失败且权重步数不变、
   暂扣阻塞、迟到拒收、取消、手动 SGD 数值对账、15 步损失下降、重置；
   以及本次修复新增的 11 项：`lr=1.79e308` 同步/暂扣两条路径均拒绝并保留状态、
   状态查询损失有限且与提交值一致、拒绝不触发减半、减半后的倍数继续生效、
   中间乘积溢出但分数可表示、中间求和溢出但均值可表示、`lr·g` 溢出但候选权重可表示、
   最终值超限报告原因、调低学习率后可继续训练，以及 HTTP 层的严格 JSON 序列化。
2. **真实 HTTP 试跑**（Flask 开发服务器 + urllib 逐接口调用，`/api/state` 用严格 JSON 解析器）：
   - `POST /api/config/lr {"lr":1.79e308}` 后单步 → `status=invalid_update`，
     `reason_code=linear_scores`，`reason=更新后存在训练样本的线性分数超出 float64 有限范围`，
     `details={"samples_over_limit":29,"total_samples":48,"max_abs_score":"4.314101e+308",...}`；
     `step=0`、`w=[0,0]`、`b=0`、`scale=1024.0`、`loss=0.6931471805599453` 全部保持原值；
   - `/api/state` 返回的 `loss` 与单步响应一致（均为 0.6931471805599453，非 NaN），
     且响应体不含 `Infinity`/`NaN` 字面量，浏览器 `JSON.parse` 可正常解析；
   - 暂扣模式同样拒绝：`begin_step(hold_worker=0)` → `held`，
     `release` → `invalid_update`，`step=0`、`scale=1024.0`；
   - 调低学习率到 0.5 后连续 5 步：`step=5`、`loss=0.20413377897036`、
     `w=[0.9179, 0.5939]、b=-0.008686`；
   - 建议倍数 139024.4 的正常溢出链路不受影响：首轮 `scaled_w=['-inf','-inf']`、
     放行后减半至 69512.2 并重算（尝试 2）、迟到首轮 `late_rejected`、放行尝试 2 后更新成功；
   - 先因 FP16 溢出把倍数减半到 69512.2，再设 `lr=1.79e308` 触发拒绝：
     拒绝后 `scale` 仍为 69512.2（未被再次减半，也未回退）；
   - 训练页 GET / 返回 200，含「演示：学习率过大 → SGD 提交被拒绝」按钮；
     用真实快照在 Node 中执行页面脚本，拒绝原因与 `step/weights/loss` 均正常渲染，
     `scaled_w="inf"` 等字符串值显示为 `-inf` 而不报错。
3. **数值边界单测**（直接调用 `classifier.evaluate_candidate`）：
   - `x·w` 中间乘积溢出（`1e200·1e200 − 1e200·1e200`）但最终分数为 0 → 接受；
   - 48 项损失逐项求和溢出但均值 1.7e308 可表示 → 接受，且与 `bce_loss` 完全一致；
   - `lr·g` 乘积溢出、但与旧权重抵消后候选值有限 → 接受；无抵消时 → 报告 `weights`。

复现命令：

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

## 六、未完成 / 已知限制

- **Docker Compose 未能在本环境实际启动**：本沙箱没有 `docker` 命令、没有
  `/var/run/docker.sock`，也没有创建用户命名空间的权限（`unshare -Ur` 返回
  `Operation not permitted`），因此无法执行 `docker compose up --build`。
  `Dockerfile`（python:3.11-slim + `flask==3.1.3`/`numpy==2.4.6`）与
  `docker-compose.yml`（8000 端口映射）保持原样且未改动；
  本次页面验证改用同版本依赖的 Flask 开发服务器（监听 127.0.0.1:8126）完成。
  需在有 Docker 的环境执行 `docker compose up --build` 做最终确认。
- Dockerfile 中的镜像基于 Linux x86_64，`Decimal` 判定与平台无关，不依赖 `longdouble`
  的位宽，因此在其他平台上判定结果一致。
- `/api/state` 中 FP16 缩放结果（可能为 inf/nan）改为字符串输出（`"inf"` 等），
  这是对 API 响应格式的兼容性变更：旧前端若按数字解析 `scaled_w`/`scaled_b` 需要调整。
- “两个工作者”为同一进程内的逻辑模拟（两个等量分片 + 独立梯度计算 + 独立 FP16 结果），
  非跨进程/跨网络分布式；线程锁保证编排状态一致。
- 训练状态保存在进程内存中，重启即恢复初始值；未做持久化。
- 使用 Flask 内置开发服务器，适合演示；若上生产建议换 gunicorn/uwsgi。
- 数据集为固定种子的线性可分合成数据（48 个样本），未接入真实产线数据与文件上传。
- `Decimal` 校验只为提交与状态查询的数值正确性服务，单次快照约 4 ms、单步约 8 ms（48 样本），
  对演示规模无影响；若扩展到大数据集需要改成向量化或按需计算。
