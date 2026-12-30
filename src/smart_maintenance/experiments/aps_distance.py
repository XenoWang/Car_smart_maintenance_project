"""B2 全局距离、B3 分层距离与 B4 加权分层距离。训练行交叉拟合。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted

from smart_maintenance.data.aps_features import HISTOGRAM_GROUPS
from smart_maintenance.experiments.aps_shapes import _distances, _prototype, _ratios

DISTANCE_COLUMNS = tuple(
    f"distance__{group}_{label}_{metric}"
    for group in HISTOGRAM_GROUPS
    for label in ("neg", "pos")
    for metric in ("emd", "chi2")
)
LOCAL_DISTANCE_COLUMNS = tuple(
    name.replace("distance__", "distance_local__", 1) for name in DISTANCE_COLUMNS
)
B3_COLUMNS = DISTANCE_COLUMNS + LOCAL_DISTANCE_COLUMNS
STRATIFY_COLUMN = "aa_000"
STRATA_QUANTILES = (0.5, 0.95)
MIN_SUPPORT = 5
PRIOR_SUPPORT = 5
_N_STRATA = len(STRATA_QUANTILES) + 1


def _check_frame(frame: pd.DataFrame) -> None:
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("直方图样本索引和输入字段必须唯一")


def _stratify_values(frame: pd.DataFrame) -> np.ndarray:
    if STRATIFY_COLUMN not in frame:
        raise ValueError(f"缺少分层字段 {STRATIFY_COLUMN}")
    column = frame[STRATIFY_COLUMN]
    observed = column.notna().to_numpy(dtype=bool)
    values = np.full(len(frame), np.nan)
    if not observed.any():
        return values
    if pd.api.types.infer_dtype(column, skipna=True) not in {
        "integer",
        "floating",
        "mixed-integer-float",
        "decimal",
    }:
        raise ValueError(f"{STRATIFY_COLUMN} 分层字段必须为实数")
    try:
        values[observed] = column[observed].to_numpy(dtype=float)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(f"{STRATIFY_COLUMN} 分层字段无法转换为有限实数") from exc
    if not np.isfinite(values[observed]).all():
        raise ValueError(f"{STRATIFY_COLUMN} 分层字段不能包含无穷值")
    return values


def _edges(values: np.ndarray) -> np.ndarray:
    observed = values[~np.isnan(values)]
    if not observed.size:
        return np.empty(0)
    edges = np.quantile(observed, STRATA_QUANTILES)
    if not np.isfinite(edges).all():
        raise ValueError("分层边界必须是有限数")
    return edges


def _strata(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    # -1 表示按该训练部分的全局原型处理。相等的分界点不拆开同值样本。
    if not edges.size:
        return np.full(len(values), -1, dtype=int)
    strata = np.searchsorted(edges, values, side="left")
    strata[np.isnan(values)] = -1
    return strata


def _local(
    rows: np.ndarray,
    source: np.ndarray,
    strata: np.ndarray,
    prototype: np.ndarray,
    *,
    adaptive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    # 逐组、逐类计数，分层字段缺失的训练行只影响全局原型。
    support = np.bincount(strata[source & (strata >= 0)], minlength=_N_STRATA)
    local = np.tile(prototype, (_N_STRATA, 1))
    for layer in np.flatnonzero(support >= (1 if adaptive else MIN_SUPPORT)):
        center = _prototype(rows[source & (strata == layer)])
        if adaptive:
            # B4 在计算距离前混合分布。无局部观测的层保留同组同类的全局原型。
            n = int(support[layer])
            weight = n / (n + PRIOR_SUPPORT)
            center = prototype + weight * (center - prototype)
        local[layer] = center
    return local, support


def _project(
    result: np.ndarray,
    offset: int,
    rows: np.ndarray,
    target: np.ndarray,
    prototype: np.ndarray,
    strata: np.ndarray | None,
    local: np.ndarray | None,
) -> None:
    if not target.any() or not np.isfinite(prototype).all():
        return
    held_out = rows[target]
    result[target, offset], result[target, offset + 1] = _distances(held_out, prototype)
    if strata is not None and local is not None:
        layers = strata[target]
        references = local[layers]
        references[layers < 0] = prototype
        start = len(DISTANCE_COLUMNS) + offset
        result[target, start], result[target, start + 1] = _distances(held_out, references)


class DistanceFeatures(TransformerMixin, BaseEstimator):
    """每组原始分箱分别计算到负类和正类的搬运距离与对称卡方距离。"""

    def __init__(
        self,
        n_splits: int = 3,
        random_state: int = 42,
        *,
        stratified: bool = False,
        adaptive: bool = False,
    ) -> None:
        self.n_splits = n_splits
        self.random_state = random_state
        self.stratified = stratified
        self.adaptive = adaptive

    def __setstate__(self, state: dict[str, object]) -> None:
        # 早期 B2 产物没有分层参数，保留原有列契约及 sklearn 的克隆能力。
        state.setdefault("stratified", False)
        state.setdefault("stratified_", False)
        state.setdefault("adaptive", False)
        super().__setstate__(state)

    def _learn(self, X: pd.DataFrame, y: pd.Series | np.ndarray, result: np.ndarray | None) -> None:
        _check_frame(X)
        if isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError("直方图训练标签的索引和顺序必须与样本一致")
        labels = np.asarray(y)
        if (
            labels.ndim != 1
            or len(labels) != len(X)
            or np.ma.is_masked(y)
            or pd.isna(labels).any()
            or pd.api.types.infer_dtype(labels, skipna=False)
            not in {"boolean", "integer", "floating", "mixed-integer-float"}
            or set(np.unique(labels)) != {0, 1}
        ):
            raise ValueError("直方图原型需要等长的一维标签，且同时包含 0 和 1")
        if type(self.n_splits) is not int or not 2 <= self.n_splits <= len(X):
            raise ValueError("交叉拟合折数必须为 2 到训练样本数之间的整数")
        if type(self.random_state) is not int or not 0 <= self.random_state < 2**32:
            raise ValueError("交叉拟合需要有效的整数随机种子")
        if not isinstance(self.stratified, bool):
            raise ValueError("stratified 必须是布尔值")
        if not isinstance(self.adaptive, bool) or (self.adaptive and not self.stratified):
            raise ValueError("adaptive 必须是布尔值，且仅可在分层模式下启用")
        values = _stratify_values(X) if self.stratified else None
        edges = _edges(values) if values is not None else None
        strata = _strata(values, edges) if values is not None and edges is not None else None

        # 分折不依赖标签。每折只计算一遍分位数，供所有分箱组和类别共用。
        splits: list[tuple[np.ndarray, np.ndarray | None]] = []
        if result is not None:
            splitter = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
            for train_ids, held_out in splitter.split(X):
                mask = np.zeros(len(X), dtype=bool)
                mask[held_out] = True
                layers = _strata(values, _edges(values[train_ids])) if values is not None else None
                splits.append((mask, layers))

        prototypes = np.full((len(HISTOGRAM_GROUPS), 2, 10), np.nan)
        shape = (len(HISTOGRAM_GROUPS), 2, _N_STRATA)
        local_prototypes = np.full((*shape, 10), np.nan) if self.stratified else None
        local_support = np.zeros(shape, dtype=int) if self.stratified else None
        for index, group in enumerate(HISTOGRAM_GROUPS):
            rows = _ratios(X, group)
            valid = np.isfinite(rows).all(axis=1)
            for label in (0, 1):
                source = valid & (labels == label)
                if not source.any():
                    continue
                prototypes[index, label] = _prototype(rows[source])
                if (
                    strata is not None
                    and local_prototypes is not None
                    and local_support is not None
                ):
                    local_prototypes[index, label], local_support[index, label] = _local(
                        rows, source, strata, prototypes[index, label], adaptive=self.adaptive
                    )
                if result is None:
                    continue
                for held, layers in splits:
                    train = source & ~held
                    if not train.any():
                        continue
                    global_fold = _prototype(rows[train])
                    local = (
                        _local(rows, train, layers, global_fold, adaptive=self.adaptive)[0]
                        if layers is not None
                        else None
                    )
                    _project(
                        result,
                        4 * index + 2 * label,
                        rows,
                        valid & held,
                        global_fold,
                        layers,
                        local,
                    )
        # 所有分箱和折都成功后才发布状态。缺少有效原型的类别不回退到其他类别。
        self.prototypes_ = prototypes
        self.stratified_ = self.stratified
        self.stratum_edges_ = edges
        self.local_prototypes_ = local_prototypes
        self.local_support_ = local_support
        self.n_features_in_ = X.shape[1]

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> DistanceFeatures:
        self._learn(X, y, None)
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> pd.DataFrame:
        columns = B3_COLUMNS if self.stratified else DISTANCE_COLUMNS
        result = np.full((len(X), len(columns)), np.nan)
        self._learn(X, y, result)
        return pd.DataFrame(result, index=X.index, columns=columns)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "prototypes_")
        _check_frame(X)
        columns = B3_COLUMNS if self.stratified_ else DISTANCE_COLUMNS
        strata = None
        local_prototypes = None
        if self.stratified_:
            if self.stratum_edges_ is None or self.local_prototypes_ is None:
                raise ValueError("缺少已拟合的分层边界或原型")
            strata = _strata(_stratify_values(X), self.stratum_edges_)
            local_prototypes = self.local_prototypes_
        result = np.full((len(X), len(columns)), np.nan)
        for index, group in enumerate(HISTOGRAM_GROUPS):
            rows = _ratios(X, group)
            valid = np.isfinite(rows).all(axis=1)
            for label in (0, 1):
                local = local_prototypes[index, label] if local_prototypes is not None else None
                _project(
                    result,
                    4 * index + 2 * label,
                    rows,
                    valid,
                    self.prototypes_[index, label],
                    strata,
                    local,
                )
        return pd.DataFrame(result, index=X.index, columns=columns)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        check_is_fitted(self, "prototypes_")
        return np.asarray(B3_COLUMNS if self.stratified_ else DISTANCE_COLUMNS, dtype=object)
