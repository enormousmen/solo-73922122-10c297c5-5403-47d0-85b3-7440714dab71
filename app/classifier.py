# -*- coding: utf-8 -*-
"""CPU 二分类器（逻辑回归）与合成产线缺陷数据。

样本特征：
  x1 温度偏差、x2 振动幅度（已标准化）
标签：
  y=1 缺陷品，y=0 合格品

只用 NumPy，跑在 CPU 上。两个训练工作者各自拿到同一批样本的等量分片，
独立在本地用当前权重计算平均梯度（FP32），再交给训练编排器做
FP16 缩放/溢出判定/还原与 SGD 更新。
"""
from __future__ import annotations

import decimal
from decimal import Decimal, localcontext

import numpy as np

# FP16 有限值上限（超过它转成 float16 会变成 inf）
FP16_MAX = float(np.finfo(np.float16).max)  # 65504.0
# float64 有限值上限（更新后的权重/偏置/线性分数/损失都必须落在其中）
FLOAT64_MAX = float(np.finfo(np.float64).max)  # 1.7976931348623157e308
_FLOAT64_MAX_DEC = Decimal(FLOAT64_MAX)

# 扩展精度判定用 Decimal：float64 的乘法/求和在中间步骤可能溢出，
# 但最终值仍可能可表示。Decimal 不依赖平台（Windows 上
# np.longdouble 其实就是 float64），能精确判断“中间溢出、结果有限”。
_DEC_PREC = 50
# |z| 超过该阈值时 exp(-|z|) 在 50 位精度下已完全可忽略
_EXP_NEGLIGIBLE = Decimal(200)


def _decimal_context() -> decimal.Context:
    ctx = decimal.Context(prec=_DEC_PREC)
    ctx.Emax = decimal.MAX_EMAX
    ctx.Emin = decimal.MIN_EMIN
    return ctx


def _dec(value) -> Decimal:
    """float64 / int / Decimal → Decimal（float64 的转换是精确的）。"""
    if isinstance(value, Decimal):
        return value
    return Decimal(float(value))


def decimal_to_float64(value: Decimal) -> float | None:
    """Decimal → float64；超出 float64 有限范围时返回 None（严格按上限判定）。"""
    if not value.is_finite() or abs(value) > _FLOAT64_MAX_DEC:
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def format_extended(value) -> str:
    """把可能超出 float64 范围的数值格式化为字符串。

    失败报告里可能出现超出 float64 范围的中间值，必须先转成字符串，
    避免把 Infinity/NaN 写进 JSON（浏览器 JSON.parse 会直接报错）。
    """
    try:
        d = _dec(value)
    except (TypeError, ValueError, OverflowError):
        return str(value)
    if d.is_nan():
        return "nan"
    if d.is_infinite():
        return "inf" if d > 0 else "-inf"
    if d == 0:
        return "0"
    f = decimal_to_float64(d)
    if f is not None:
        return f"{f:.6g}"
    with localcontext(_decimal_context()):
        return f"{+d:.6e}"


def _linear_scores(x: np.ndarray, w: np.ndarray, b: float) -> list[Decimal]:
    """用 Decimal 精确计算每个样本的线性分数 x·w + b。

    使用 float64 的精确十进制表示做乘加，因此 float64 下会溢出的
    中间乘积/求和不会影响最终结果的可判定性。
    """
    rows = x.tolist()
    wd = [_dec(v) for v in w.tolist()]
    bd = _dec(b)
    with localcontext(_decimal_context()):
        scores = []
        for row in rows:
            z = bd
            for xv, wv in zip(row, wd):
                z += _dec(xv) * wv
            scores.append(z)
        return scores


def _mean_bce(scores: list[Decimal], y: np.ndarray) -> tuple[Decimal, Decimal]:
    """由线性分数算整批平均 BCE（Decimal 精确累加）。

    单项 BCE 的稳定写法：max(z,0) - z·y + log1p(exp(-|z|))，恒为非负。
    逐项和在 float64 下可能溢出，但平均值仍可表示，因此用 Decimal 求和。
    返回 (平均值, 总和)。
    """
    ys = [_dec(v) for v in y.tolist()]
    with localcontext(_decimal_context()):
        total = Decimal(0)
        for z, yv in zip(scores, ys):
            az = -z if z < 0 else z
            if az > _EXP_NEGLIGIBLE:
                softplus_neg = Decimal(0)
            else:
                softplus_neg = (Decimal(1) + (-az).exp()).ln()
            term = (z if z > 0 else Decimal(0)) - z * yv + softplus_neg
            total += term
        return total / Decimal(len(scores)), total


def sgd_candidate(old_w: np.ndarray, old_b: float, lr: float,
                  avg_w: np.ndarray, avg_b: float) -> tuple[list[Decimal], Decimal]:
    """用 Decimal 计算 SGD 候选值 w - lr·g。

    lr·g 作为中间乘积即使超出 float64（例如 1.5×max），只要相减后的
    最终权重仍可表示，这里就能得到有限结果。
    """
    with localcontext(_decimal_context()):
        wd = [_dec(old_w[i]) - _dec(lr) * _dec(avg_w[i])
              for i in range(len(old_w))]
        bd = _dec(old_b) - _dec(lr) * _dec(avg_b)
        return wd, bd


def evaluate_candidate(x: np.ndarray, y: np.ndarray,
                       w, b) -> dict:
    """校验一个候选状态是否可以提交。

    规则：权重、偏置、每个训练样本的线性分数 z、整批平均 BCE 都必须是
    float64 有限值。所有判定在 Decimal 中完成：中间乘积或求和即便在
    float64 下溢出，只要最终值可表示，仍返回有限结果并允许提交。

    参数 w/b 可以是 float64 序列，也可以是 Decimal（SGD 候选值）。
    返回 dict：
      ok=True  -> {"ok": True, "loss": float, "w": [...], "b": float,
                   "details": {...}}（w/b 为舍入后的 float64 提交值）
      ok=False -> {"ok": False, "reason_code": str, "reason": str,
                   "details": {...}}（details 中不含非有限浮点数）
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    # 1) 权重与偏置本身必须落在 float64 有限范围内
    w_dec = [_dec(v) for v in np.asarray(w, dtype=object).tolist()]
    b_dec = _dec(b)
    w64 = [decimal_to_float64(v) for v in w_dec]
    b64 = decimal_to_float64(b_dec)
    if any(v is None for v in w64) or b64 is None:
        return {
            "ok": False,
            "reason_code": "weights",
            "reason": "更新后的权重或偏置超出 float64 有限范围",
            "details": {
                "w": [format_extended(v) for v in w_dec],
                "b": format_extended(b_dec),
                "float64_max": FLOAT64_MAX,
            },
        }

    # 2) 每个样本的线性分数必须是 float64 有限值
    scores = _linear_scores(x, np.asarray(w64, dtype=np.float64), b64)
    max_abs = max((abs(z) for z in scores), default=Decimal(0))
    if max_abs > _FLOAT64_MAX_DEC:
        over = sum(1 for z in scores if abs(z) > _FLOAT64_MAX_DEC)
        return {
            "ok": False,
            "reason_code": "linear_scores",
            "reason": "更新后存在训练样本的线性分数超出 float64 有限范围",
            "details": {
                "samples_over_limit": int(over),
                "total_samples": int(x.shape[0]),
                "max_abs_score": format_extended(max_abs),
                "float64_max": FLOAT64_MAX,
            },
        }

    # 3) 整批平均 BCE 必须是 float64 有限值
    mean, total = _mean_bce(scores, y)
    loss = decimal_to_float64(mean)
    if loss is None:
        return {
            "ok": False,
            "reason_code": "loss",
            "reason": "整批平均 BCE 损失超出 float64 有限范围",
            "details": {
                "mean_bce": format_extended(mean),
                "sum_bce": format_extended(total),
                "float64_max": FLOAT64_MAX,
            },
        }

    return {
        "ok": True,
        "loss": loss,
        "w": w64,
        "b": b64,
        "details": {
            "max_abs_score": format_extended(max_abs),
            "total_samples": int(x.shape[0]),
        },
    }


def build_dataset(n_per_class: int = 24, seed: int = 20261126) -> tuple[np.ndarray, np.ndarray]:
    """构造线性可分的二分类数据集，固定随机种子保证可复现。"""
    rng = np.random.default_rng(seed)
    good = rng.normal(loc=(-1.2, -1.0), scale=0.75, size=(n_per_class, 2))
    bad = rng.normal(loc=(1.2, 1.0), scale=0.75, size=(n_per_class, 2))
    x = np.vstack([good, bad]).astype(np.float64)
    y = np.concatenate([np.zeros(n_per_class, dtype=np.float64),
                        np.ones(n_per_class, dtype=np.float64)])
    # 打乱顺序
    order = rng.permutation(x.shape[0])
    return x[order], y[order]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    """整批样本的平均二元交叉熵损失（Decimal 精确累加，数值稳定写法）。

    逐项和在 float64 下可能溢出，而平均值仍可表示；用 Decimal 累加后
    状态查询给出的损失与 SGD 提交时校验通过的损失完全一致。
    权重/偏置非有限时返回 nan（正常情况下不会出现，提交前已校验）。
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w64 = [decimal_to_float64(_dec(v)) for v in np.asarray(w, dtype=object).tolist()]
    b64 = decimal_to_float64(_dec(b))
    if any(v is None for v in w64) or b64 is None:
        return float("nan")
    scores = _linear_scores(x, np.asarray(w64, dtype=np.float64), b64)
    mean, _ = _mean_bce(scores, y)
    return float(mean)


def shard_avg_gradient(x: np.ndarray, y: np.ndarray,
                       w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    """单个工作者在自己的样本分片上计算平均梯度（FP32/FP64 运算）。

    模型 p = sigmoid(x·w + b)，损失对参数的平均梯度：
      grad_w = mean((p - y) * x, axis=0)
      grad_b = mean(p - y)
    """
    p = sigmoid(x @ w + b)
    err = p - y
    grad_w = (x * err[:, None]).mean(axis=0)
    grad_b = float(err.mean())
    return np.asarray(grad_w, dtype=np.float64), grad_b


def scale_to_fp16(grad_w: np.ndarray, grad_b: float,
                  scale: float) -> tuple[np.ndarray, np.float16, bool]:
    """平均梯度乘本轮缩放倍数后转 FP16，并判定是否溢出（含 NaN/inf）。"""
    # 溢出是预期内的受控情况，靠 isfinite 判定，屏蔽 NumPy 的 cast 告警
    with np.errstate(over="ignore"):
        scaled_w = (grad_w * scale).astype(np.float16)
        scaled_b = np.float16(grad_b * scale)
    finite = bool(np.isfinite(scaled_w).all() and np.isfinite(scaled_b))
    return scaled_w, scaled_b, finite


def unscale_fp16(scaled_w: np.ndarray, scaled_b: np.float16,
                 scale: float) -> tuple[np.ndarray, float]:
    """把 FP16 缩放梯度以 FP32 还原尺度。"""
    return scaled_w.astype(np.float64) / scale, float(np.float64(scaled_b) / scale)
