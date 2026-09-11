"""评估指标: 分类摘要 + 成本矩阵 + 概率校准."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

Labels: TypeAlias = np.ndarray | list[int] | pd.Series
Scores: TypeAlias = np.ndarray | list[float] | pd.Series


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
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_fp = int(((y_true == 0) & (y_pred == 1)).sum())
    n_fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return float(n_fp * cost_fp + n_fn * cost_fn), n_fp, n_fn


def classification_summary(
    y_true: Labels,
    y_pred: Labels,
    y_score: Scores | None = None,
) -> dict[str, float]:
    """二分类指标摘要 (精确率/召回率/F1/AUC)."""
    summary = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None:
        summary["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return summary


def expected_calibration_error(
    y_true: Labels, y_score: Scores, n_bins: int = 10
) -> float:
    """期望校准误差 (ECE): 预测概率与真实频率的加权平均偏差."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.digitize(y_score, bins[1:-1])
    ece, n = 0.0, len(y_true)
    for i in range(n_bins):
        mask = indices == i
        if not mask.any():
            continue
        ece += mask.sum() / n * abs(float(y_true[mask].mean()) - float(y_score[mask].mean()))
    return float(ece)


def find_cost_optimal_threshold(
    y_true: Labels,
    y_score: Scores,
    cost_fp: float = 10.0,
    cost_fn: float = 500.0,
    thresholds: np.ndarray | None = None,
) -> tuple[float, float]:
    """在标签与预测概率上搜索成本最优决策阈值.

    阈值应在**训练集**(或交叉验证的 OOF 预测)上选择, 测试集仅用于
    最终评估, 避免数据泄漏. 漏检成本远高于误检时, 最优阈值会
    自动偏向更低值 (更激进地召回故障).

    Returns:
        (最优阈值, 该阈值下的总成本)
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold, best_cost = 0.5, float("inf")
    for t in thresholds:
        cost, _, _ = maintenance_cost(y_true, (y_score >= t).astype(int), cost_fp, cost_fn)
        if cost < best_cost:
            best_threshold, best_cost = float(t), cost
    return best_threshold, best_cost
