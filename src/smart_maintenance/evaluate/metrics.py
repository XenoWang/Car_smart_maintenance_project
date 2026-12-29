"""评估指标: 分类摘要 + 成本矩阵 + 概率校准."""

from __future__ import annotations

from datetime import date, time, timedelta
from math import isfinite
from numbers import Real
from typing import TypeAlias

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

Labels: TypeAlias = np.ndarray | list[int] | pd.Series
Scores: TypeAlias = np.ndarray | list[float] | pd.Series


def decision_threshold(value: object) -> float:
    """训练、报告和已加载模型共用同一阈值边界，避免无效值静默判为全负。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("分类阈值必须是 [0, 1] 内的数值")
    try:
        threshold = float(value)
    except OverflowError as exc:
        raise ValueError("分类阈值超出可表示的数值范围") from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("分类阈值必须是 [0, 1] 内的数值")
    return threshold


def _check_pair(left: Labels, right: Labels | Scores) -> None:
    if (
        isinstance(left, pd.Series)
        and isinstance(right, pd.Series)
        and not left.index.equals(right.index)
    ):
        raise ValueError("带索引的真值与预测必须按相同的样本顺序配对")


def _binary(values: Labels, size: int | None = None) -> np.ndarray:
    labels = require_real_input(values, "标签")
    if labels.ndim != 1 or not labels.size or (size is not None and labels.size != size):
        raise ValueError("标签必须是非空、等长的一维序列")
    if pd.isna(labels).any() or not np.isin(labels, [0, 1]).all():
        raise ValueError("标签只能为 0 或 1")
    return labels.astype(int, copy=False)


def require_real_input(values: object, field: str) -> np.ndarray:
    """拒绝会丢失虚部或被解释成底层时间刻度的值，不改变数值类型。"""
    # np.asarray 会丢弃 MaskedArray 的掩码，暴露被遮蔽的底层值。
    if isinstance(values, np.ma.MaskedArray) and np.ma.is_masked(values):
        raise ValueError(f"{field}不能包含被掩码遮蔽的值")
    raw = np.asarray(values)
    invalid = (complex, np.complexfloating, date, time, timedelta, np.datetime64, np.timedelta64)
    if raw.dtype.kind in "cMm" or (
        raw.dtype.kind == "O" and any(isinstance(value, invalid) for value in raw.flat)
    ):
        raise ValueError(f"{field}必须使用实数，不能使用复数、日期或带单位的时长")
    return raw


def as_real_values(values: object, field: str) -> np.ndarray:
    """校验后转成浮点数，保留原始形状。"""
    raw = require_real_input(values, field)
    try:
        return raw.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field}无法转换为实数") from exc


def _probabilities(values: Scores, size: int | None = None) -> np.ndarray:
    scores = as_real_values(values, "概率或候选阈值")
    if scores.ndim != 1 or not scores.size or (size is not None and scores.size != size):
        raise ValueError("概率或候选阈值必须是非空一维序列，预测长度需与标签一致")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("概率或候选阈值必须在 [0, 1] 内")
    return scores


def _validate_costs(cost_fp: float, cost_fn: float) -> None:
    if not all(
        isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) and v >= 0
        for v in (cost_fp, cost_fn)
    ):
        raise ValueError("误报和漏报权重必须是非负有限数")


def maintenance_cost(
    y_true: Labels,
    y_pred: Labels,
    cost_fp: float = 10.0,
    cost_fn: float = 500.0,
) -> tuple[float, int, int]:
    """成本矩阵 (Scania APS 竞赛口径): 不必要检查=10, 漏检故障=500.

    Returns:
        (总成本, 误检数, 漏检数)
    """
    _check_pair(y_true, y_pred)
    y_true = _binary(y_true)
    y_pred = _binary(y_pred, len(y_true))
    _validate_costs(cost_fp, cost_fn)
    n_fp = int(((y_true == 0) & (y_pred == 1)).sum())
    n_fn = int(((y_true == 1) & (y_pred == 0)).sum())
    total = n_fp * float(cost_fp) + n_fn * float(cost_fn)
    if not isfinite(total):
        raise ValueError("分类总成本超出可表示的数值范围")
    return total, n_fp, n_fn


def classification_summary(
    y_true: Labels,
    y_pred: Labels,
    y_score: Scores | None = None,
) -> dict[str, float]:
    """二分类指标摘要 (精确率/召回率/F1/AUC)."""
    _check_pair(y_true, y_pred)
    if y_score is not None:
        _check_pair(y_true, y_score)
        _check_pair(y_pred, y_score)
    y_true = _binary(y_true)
    y_pred = _binary(y_pred, len(y_true))
    summary = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        scores = as_real_values(y_score, "AUC 评分")
        if scores.shape != y_true.shape or np.unique(y_true).size < 2:
            raise ValueError("AUC 要求一维等长评分且真值包含两个类别")
        summary["roc_auc"] = float(roc_auc_score(y_true, scores))
    return summary


def expected_calibration_error(
    y_true: Labels, y_score: Scores, n_bins: int = 10
) -> float:
    """期望校准误差 (ECE): 预测概率与真实频率的加权平均偏差."""
    _check_pair(y_true, y_score)
    y_true = _binary(y_true)
    y_score = _probabilities(y_score, len(y_true))
    if not isinstance(n_bins, (int, np.integer)) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("分箱数必须为正整数")
    count = int(n_bins)  # NumPy 小整数在加一时可能溢出。
    # 每箱的样本数乘以平均偏差，等于该箱误差之和的绝对值。
    if count <= 65_536:
        edges = np.linspace(0.0, 1.0, count + 1)[1:-1]
        totals = np.bincount(np.digitize(y_score, edges), weights=y_true - y_score)
        return float(np.abs(totals).sum() / len(y_true))

    # 极细网格只记录有样本的箱。使用整数运算避免超大箱号溢出，1 归入最后一箱。
    occupied: dict[int, float] = {}
    for label, score in zip(y_true, y_score, strict=True):
        numerator, denominator = float(score).as_integer_ratio()
        index = min(count - 1, numerator * count // denominator)
        occupied[index] = occupied.get(index, 0.0) + float(label - score)
    return sum(abs(value) for value in occupied.values()) / len(y_true)


def find_cost_optimal_threshold(
    y_true: Labels,
    y_score: Scores,
    cost_fp: float = 10.0,
    cost_fn: float = 500.0,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """在训练集或折外预测上选择阈值，判正条件为概率大于等于阈值。

    未指定候选时用观测分数和端点覆盖 [0, 1] 内的不同决策，并列时选最小候选。
    显式传入网格时仅比较该网格，并列时沿用传入顺序。

    Returns:
        (最优阈值, 该阈值下的总成本)
    """
    _check_pair(y_true, y_score)
    labels = _binary(y_true)
    scores = _probabilities(y_score, len(labels))
    _validate_costs(cost_fp, cost_fn)
    candidates = (
        np.unique(np.r_[0.0, scores, 1.0])
        if thresholds is None
        else _probabilities(thresholds)
    )
    # 左侧插入点只计严格小于阈值的分数，相同分数一起判正。
    negatives = np.sort(scores[labels == 0])
    positives = np.sort(scores[labels == 1])
    fp = len(negatives) - np.searchsorted(negatives, candidates, side="left")
    fn = np.searchsorted(positives, candidates, side="left")
    # 整型权重与整型数组直接相乘可能溢出为负成本。
    with np.errstate(over="ignore"):
        costs = fp * float(cost_fp) + fn * float(cost_fn)
    best = int(np.argmin(costs))
    if not np.isfinite(costs[best]):
        raise ValueError("分类总成本超出可表示的数值范围")
    return float(candidates[best]), float(costs[best])
