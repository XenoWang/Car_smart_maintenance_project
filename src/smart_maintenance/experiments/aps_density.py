"""N1 折内邻域密度。训练样本交叉构造，推理仅查询已拟合的参照库。"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from smart_maintenance.data.aps_features import HISTOGRAM_GROUPS
from smart_maintenance.evaluate.metrics import require_real_input
from smart_maintenance.experiments.aps_neighbors import _rank_numerators
from smart_maintenance.experiments.aps_shapes import _ratios

DENSITY_COLUMNS = tuple(
    f"density__{view}_{stat}"
    for view in ("raw", "shape")
    for stat in ("nearest_positive", "nearest_negative", "gap", "positive_20", "positive_100")
)
_QUERY_BLOCK = 96
_REFERENCE_BLOCK = 2048
_WORKERS = 8


def _inputs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if not frame.index.is_unique or not frame.columns.is_unique or "class" in frame:
        raise ValueError("邻域输入的行号和字段必须唯一，且不能含 class 标签")
    if any(
        pd.api.types.infer_dtype(column, skipna=True)
        not in {"integer", "floating", "mixed-integer-float", "decimal", "empty"}
        for _, column in frame.items()
    ):
        raise ValueError("邻域输入必须为原始实数特征")
    raw = frame.to_numpy()
    if raw.dtype.kind == "O":
        raw = np.where(pd.isna(raw), np.nan, raw)
    values = raw.astype(float, copy=False)
    if np.isinf(values).any():
        raise ValueError("邻域输入不能包含无穷值")
    cdfs = np.stack(
        [np.cumsum(_ratios(frame, group)[:, :-1], axis=1) for group in HISTOGRAM_GROUPS],
        axis=1,
    )
    return values, cdfs


def _percentiles(values: np.ndarray, ordered: dict[int, np.ndarray]) -> np.ndarray:
    # 保持与 aps_neighbors 诊断相同的中秩。只在参照库内决定哪些字段可用。
    ranks = np.full((len(values), len(ordered)), np.nan)
    for col, (position, sample) in enumerate(ordered.items()):
        column = values[:, position]
        observed = np.isfinite(column)
        ranks[observed, col] = _rank_numerators(sample, column[observed]) / (2 * len(sample))
    return ranks


@dataclass
class _View:
    points: np.ndarray
    missing: np.ndarray
    mass: np.ndarray

    @classmethod
    def create(cls, values: np.ndarray) -> _View:
        # 二维为分位数，三维为每组九个累积概率，缺失按整组处理。
        missing = np.isnan(values if values.ndim == 2 else values[:, :, 0])
        observed = np.where(np.isnan(values), 0.0, values)
        mass = observed if values.ndim == 2 else observed.sum(axis=2)
        return cls(
            np.ascontiguousarray(observed.reshape(len(values), -1)),
            np.ascontiguousarray(missing, dtype=float),
            np.ascontiguousarray(mass),
        )


def _distances(query: _View, reference: _View, required: int) -> np.ndarray:
    """逐块求共同观测项上的平均绝对差，不生成训练库的两两距离矩阵。"""
    count = len(reference.points)
    width = query.missing.shape[1]
    units = query.points.shape[1] // width
    result = np.empty((len(query.points), count))
    available = width - query.missing.sum(axis=1, keepdims=True)
    for start in range(0, count, _REFERENCE_BLOCK):
        block = slice(start, start + _REFERENCE_BLOCK)
        missing = reference.missing[block]
        distances = cdist(query.points, reference.points[block], metric="cityblock")
        # 置零后仅单边有值的项恰好多计了该侧的质量，两边都缺失时贡献为零。
        if missing.any():
            distances -= query.mass @ missing.T
        if query.missing.any():
            distances -= query.missing @ reference.mass[block].T
        shared = available - missing.sum(axis=1) + query.missing @ missing.T
        valid = shared >= required
        np.divide(distances, units * shared, out=distances, where=valid)
        distances[~valid] = np.inf
        result[:, block] = distances
    # 单边修正可能留下几个舍入单位的残差。统一在 [0,1] 的距离尺度处理同分。
    np.maximum(result, 0.0, out=result)
    return result


def _summarize(distances: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """参照库预先按原始行号排序。只处理前 20 和 100 的边界同分。"""
    result = np.full((len(distances), 5), np.nan)
    for col, mask in enumerate((positive, ~positive)):
        best = distances.min(axis=1, where=mask, initial=np.inf)
        best[~np.isfinite(best)] = np.nan
        result[:, col] = best
    result[:, 2] = result[:, 1] - result[:, 0]
    sizes = (20, 100)
    n = len(positive)
    cuts = [j for k in sizes if k < n for j in (k - 1, k)]
    order = np.argpartition(distances, cuts, axis=1) if cuts else None
    for col, k in enumerate(sizes, 3):
        if order is None or k >= n:
            finite = np.isfinite(distances)
            hits = np.count_nonzero(finite & positive, axis=1)
        else:
            subset = order[:, :k]
            finite = np.isfinite(np.take_along_axis(distances, subset, axis=1))
            hits = np.count_nonzero(finite & positive[subset], axis=1)
            left, right = np.take_along_axis(distances, order[:, k - 1 : k + 1], axis=1).T
            # 距离有界，按浮点求和的累积误差处理恰跨截断位的并列。
            tolerance = 1e-13
            for i in np.flatnonzero(np.isfinite(left) & (right <= left + tolerance)):
                row = distances[i]
                ahead = row < left[i] - tolerance
                tied = np.flatnonzero(~ahead & (row <= left[i] + tolerance))
                free = k - np.count_nonzero(ahead)
                hits[i] = positive[ahead].sum() + positive[tied[:free]].sum()
        counts = finite.sum(axis=1)
        np.divide(hits, counts, out=result[:, col], where=counts > 0)
    return result


def _density(
    values: np.ndarray, reference: np.ndarray, positive: np.ndarray, required: int
) -> np.ndarray:
    result = np.full((len(values), 5), np.nan)
    if reference.shape[1] < required or not len(values):
        return result
    database = _View.create(reference)

    def process(start: int) -> None:
        block = slice(start, start + _QUERY_BLOCK)
        distances = _distances(_View.create(values[block]), database, required)
        result[block] = _summarize(distances, positive)

    starts = range(0, len(values), _QUERY_BLOCK)
    workers = min(_WORKERS, os.cpu_count() or 1, len(starts))
    with threadpool_limits(limits=1, user_api="blas"):
        if workers == 1:
            for start in starts:
                process(start)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                list(executor.map(process, starts))
    return result


@dataclass
class _Reference:
    ordered: dict[int, np.ndarray]
    raw: np.ndarray
    shape: np.ndarray
    positive: np.ndarray

    @classmethod
    def build(
        cls,
        rows: np.ndarray,
        ids: np.ndarray,
        raw: np.ndarray,
        cdfs: np.ndarray,
        labels: np.ndarray,
    ) -> _Reference:
        positions = rows[np.argsort(ids[rows], kind="stable")]
        values = raw[positions]
        ordered: dict[int, np.ndarray] = {}
        for i, column in enumerate(values.T):
            sample = np.sort(column[np.isfinite(column)])
            if len(sample) and sample[0] != sample[-1]:
                ordered[i] = sample
        return cls(ordered, _percentiles(values, ordered), cdfs[positions], labels[positions] == 1)

    def query(self, raw: np.ndarray, cdfs: np.ndarray) -> np.ndarray:
        ranks = _percentiles(raw, self.ordered)
        required = max(1, (len(self.ordered) + 1) // 2)
        return np.column_stack(
            (
                _density(ranks, self.raw, self.positive, required),
                _density(cdfs, self.shape, self.positive, 4),
            )
        )


class DensityFeatures(TransformerMixin, BaseEstimator):
    """每路输出最近正负例距离、负减正距离差与前 20、100 个邻居的正例比例。"""

    def __init__(self, n_splits: int = 3, random_state: int = 42) -> None:
        self.n_splits = n_splits
        self.random_state = random_state

    def _learn(self, X: pd.DataFrame, y: pd.Series | np.ndarray, result: np.ndarray | None) -> None:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("邻域训练需要带原始行号的数值表")
        if not pd.api.types.is_integer_dtype(X.index) or (X.index < 0).any() or X.index.hasnans:
            raise ValueError("邻域训练样本必须使用非负整数原始行号")
        if isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError("邻域标签索引必须与样本顺序一致")
        labels = require_real_input(y, "邻域标签")
        if (
            labels.ndim != 1
            or len(labels) != len(X)
            or pd.isna(labels).any()
            or pd.api.types.infer_dtype(labels, skipna=False)
            not in {"boolean", "integer", "floating", "mixed-integer-float"}
            or set(np.unique(labels)) != {0, 1}
        ):
            raise ValueError("邻域训练需要等长一维标签，且同时含 0 和 1")
        if type(self.n_splits) is not int or not 2 <= self.n_splits <= len(X):
            raise ValueError("邻域交叉拟合折数必须为 2 到样本数之间的整数")
        if type(self.random_state) is not int or not 0 <= self.random_state < 2**32:
            raise ValueError("邻域交叉拟合需要有效的整数随机种子")
        raw, cdfs = _inputs(X)
        ids = X.index.to_numpy()
        if result is not None:
            splitter = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
            for train, held_out in splitter.split(X):
                reference = _Reference.build(train, ids, raw, cdfs, labels)
                result[held_out] = reference.query(raw[held_out], cdfs[held_out])
                del reference
        complete = _Reference.build(np.arange(len(X)), ids, raw, cdfs, labels)
        # 所有子折和全量参照库均成功后才替换当前的预测契约。
        self.reference_ = complete
        self.input_columns_ = X.columns.copy()
        self.n_features_in_ = X.shape[1]

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> DensityFeatures:
        self._learn(X, y, None)
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> pd.DataFrame:
        result = np.full((len(X), len(DENSITY_COLUMNS)), np.nan)
        self._learn(X, y, result)
        return pd.DataFrame(result, index=X.index, columns=DENSITY_COLUMNS)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "reference_")
        if not isinstance(X, pd.DataFrame):
            raise ValueError("邻域推理需要带字段名的数值表")
        if not X.columns.is_unique:
            raise ValueError("邻域输入不能有重名列")
        missing = self.input_columns_.difference(X.columns)
        if len(missing):
            raise ValueError(f"缺少邻域原始字段 {missing.tolist()}")
        raw, cdfs = _inputs(X.loc[:, self.input_columns_])
        return pd.DataFrame(
            self.reference_.query(raw, cdfs), index=X.index, columns=DENSITY_COLUMNS
        )

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        check_is_fitted(self, "reference_")
        return np.asarray(DENSITY_COLUMNS, dtype=object)
