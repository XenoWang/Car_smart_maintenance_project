"""APS 困难样本的折外邻域。距离、覆盖门槛和排序都不使用标签。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from smart_maintenance.data.aps_features import HISTOGRAM_GROUPS
from smart_maintenance.experiments.aps_shapes import _ratios


def _rank(
    train: np.ndarray,
    truth: np.ndarray,
    total: np.ndarray,
    shared: np.ndarray,
    available: int,
    required: int,
) -> dict[str, Any]:
    valid = shared >= required
    distances = total[valid] / shared[valid]
    ids = train[valid]
    # 完全同分时按原始记录号排序。即使并列跨过第 20 或 100 名也不扩大窗口。
    order = np.lexsort((ids, distances))
    ids, distances, overlap = ids[order], distances[order], shared[valid][order]
    labels = truth[ids]
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    return {
        "eligible": len(ids),
        "available": int(available),
        "required": required,
        "neighbors": [
            {
                "row_id": int(ids[i]),
                "distance": float(distances[i]),
                "label": int(labels[i]),
                "shared": int(overlap[i]),
            }
            for i in range(min(20, len(ids)))
        ],
        "positive_20": int(labels[:20].sum()),
        "positive_100": int(labels[:100].sum()),
        "nearest_positive_rank": int(positive[0]) + 1 if positive.size else None,
        "nearest_positive_distance": float(distances[positive[0]]) if positive.size else None,
        "nearest_negative_distance": float(distances[negative[0]]) if negative.size else None,
        "first_ties": int(np.count_nonzero(distances == distances[0])) if len(ids) else 0,
    }


def _rank_numerators(ordered: np.ndarray, values: np.ndarray) -> np.ndarray:
    left = ordered.searchsorted(values, side="left")
    right = ordered.searchsorted(values, side="right")
    return left + right


def _raw_view(
    matrix: np.ndarray, train: np.ndarray, queries: np.ndarray, truth: np.ndarray
) -> list[dict[str, Any]]:
    total = np.zeros((len(queries), len(train)))
    shared = np.zeros(total.shape, dtype=np.int32)
    available = np.zeros(len(queries), dtype=int)
    usable = 0
    for column in matrix.T:
        sample = column[train]
        valid = np.isfinite(sample)
        ordered = np.sort(sample[valid])
        if not ordered.size or ordered[0] == ordered[-1]:
            continue
        usable += 1
        probe = column[queries]
        present = np.isfinite(probe)
        available += present
        if not present.any():
            continue
        # 缺测值不参与排名或分母。训练侧和查询侧都只参照本折训练样本。
        ranks = _rank_numerators(ordered, sample[valid])
        targets = _rank_numerators(ordered, probe[present])
        for i, value in zip(np.flatnonzero(present), targets, strict=True):
            # 同列分母相同，先在整数域相减，避免对称的分位差因舍入产生假排序。
            total[i, valid] += np.abs(ranks - value) / (2 * len(ordered))
            shared[i] += valid
    required = max(1, (usable + 1) // 2)
    return [
        _rank(train, truth, total[i], shared[i], available[i], required)
        for i in range(len(queries))
    ]


def _shape_view(
    cdfs: list[np.ndarray], train: np.ndarray, queries: np.ndarray, truth: np.ndarray
) -> list[dict[str, Any]]:
    total = np.zeros((len(queries), len(train)))
    shared = np.zeros(total.shape, dtype=np.int32)
    available = np.zeros(len(queries), dtype=int)
    for cdf in cdfs:
        sample = cdf[train]
        valid = np.isfinite(sample).all(axis=1)
        present = np.isfinite(cdf[queries]).all(axis=1)
        available += present
        observed = sample[valid]
        for i in np.flatnonzero(present):
            total[i, valid] += np.abs(observed - cdf[queries[i]]).mean(axis=1)
            shared[i] += valid
    return [_rank(train, truth, total[i], shared[i], available[i], 4) for i in range(len(queries))]


def neighborhood_rows(
    frame: pd.DataFrame, labels: pd.Series, folds: pd.Series, query_ids: list[int]
) -> list[dict[str, Any]]:
    """按查询顺序描述两个独立邻域，仅将其他外层折的样本作为邻居。"""
    if (
        not pd.api.types.is_integer_dtype(frame.index)
        or not frame.index.equals(pd.RangeIndex(len(frame)))
        or not labels.index.equals(frame.index)
        or not folds.index.equals(frame.index)
    ):
        raise ValueError("训练表、标签和折号必须按从 0 开始的连续行号逐行对齐")
    if not frame.columns.is_unique or "class" in frame.columns:
        raise ValueError("邻域输入不能包含重名列或 class 标签")
    if (
        labels.isna().any()
        or pd.api.types.infer_dtype(labels, skipna=False)
        not in {"boolean", "integer", "floating", "mixed-integer-float"}
        or set(labels.unique()) != {0, 1}
    ):
        raise ValueError("邻域诊断需要无缺失的二元标签")
    if (
        not pd.api.types.is_integer_dtype(folds)
        or folds.isna().any()
        or (folds < 1).any()
        or folds.nunique() < 2
    ):
        raise ValueError("外层折号必须为正整数，且至少包含两折")
    if any(
        not isinstance(i, (int, np.integer)) or isinstance(i, bool) or not 0 <= i < len(frame)
        for i in query_ids
    ) or len(set(query_ids)) != len(query_ids):
        raise ValueError("查询行号必须唯一且在训练表范围内")
    if not query_ids:
        return []
    if any(
        pd.api.types.infer_dtype(column, skipna=True)
        not in {"integer", "floating", "mixed-integer-float", "decimal", "empty"}
        for _, column in frame.items()
    ):
        raise ValueError("邻域输入必须为原始实数特征")
    values = frame.to_numpy()
    if values.dtype.kind == "O":
        values = np.where(pd.isna(values), np.nan, values)
    matrix = values.astype(float, copy=False)
    if np.isinf(matrix).any():
        raise ValueError("邻域输入不能包含无穷值")
    # 十个等距分箱的搬运距离等于前九个累积分布差绝对值的均值。
    cdfs = [np.cumsum(_ratios(frame, group)[:, :-1], axis=1) for group in HISTOGRAM_GROUPS]
    truth = labels.to_numpy(dtype=int)
    membership = folds.to_numpy()
    queries = np.asarray(query_ids, dtype=int)
    results: dict[int, dict[str, Any]] = {}
    for fold in np.unique(membership[queries]):
        train = np.flatnonzero(membership != fold)
        positive = int(truth[train].sum())
        requested = queries[membership[queries] == fold]
        # 限制累计矩阵的行数，不生成整张训练表的两两距离矩阵。
        for start in range(0, len(requested), 16):
            batch = requested[start : start + 16]
            raw = _raw_view(matrix, train, batch, truth)
            shape = _shape_view(cdfs, train, batch, truth)
            for row_id, raw_stats, shape_stats in zip(batch, raw, shape, strict=True):
                results[int(row_id)] = {
                    "row_id": int(row_id),
                    "fold": int(fold),
                    "train_positive": positive,
                    "train_negative": len(train) - positive,
                    "raw": raw_stats,
                    "shape": shape_stats,
                }
    return [results[int(i)] for i in query_ids]
