"""B2 直方图距离特征。训练行用交叉拟合，推理用训练全集的类别原型。"""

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


def _check_frame(frame: pd.DataFrame) -> None:
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("直方图样本索引和输入字段必须唯一")


def _project(
    result: np.ndarray, offset: int, rows: np.ndarray, target: np.ndarray, prototype: np.ndarray
) -> None:
    if target.any() and np.isfinite(prototype).all():
        result[target, offset], result[target, offset + 1] = _distances(rows[target], prototype)


class DistanceFeatures(TransformerMixin, BaseEstimator):
    """每组原始分箱分别计算到负类和正类的搬运距离与对称卡方距离。"""

    def __init__(self, n_splits: int = 3, random_state: int = 42) -> None:
        self.n_splits = n_splits
        self.random_state = random_state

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

        # 只按位置划分。训练行的标签改变时，其所在折及供其使用的原型保持不变。
        membership = np.empty(len(X), dtype=int)
        if result is not None:
            splitter = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
            for fold, (_, held_out) in enumerate(splitter.split(X)):
                membership[held_out] = fold

        prototypes = np.full((len(HISTOGRAM_GROUPS), 2, 10), np.nan)
        for index, group in enumerate(HISTOGRAM_GROUPS):
            rows = _ratios(X, group)
            valid = np.isfinite(rows).all(axis=1)
            for label in (0, 1):
                source = valid & (labels == label)
                if not source.any():
                    continue
                prototypes[index, label] = _prototype(rows[source])
                if result is None:
                    continue
                for fold in range(self.n_splits):
                    train = source & (membership != fold)
                    if train.any():
                        target = valid & (membership == fold)
                        _project(
                            result, 4 * index + 2 * label, rows, target, _prototype(rows[train])
                        )
        # 所有分箱和折都成功后才发布状态。缺少有效原型的类别不回退到其他类别。
        self.prototypes_ = prototypes
        self.n_features_in_ = X.shape[1]

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> DistanceFeatures:
        self._learn(X, y, None)
        return self

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> pd.DataFrame:
        result = np.full((len(X), len(DISTANCE_COLUMNS)), np.nan)
        self._learn(X, y, result)
        return pd.DataFrame(result, index=X.index, columns=DISTANCE_COLUMNS)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "prototypes_")
        _check_frame(X)
        result = np.full((len(X), len(DISTANCE_COLUMNS)), np.nan)
        for index, group in enumerate(HISTOGRAM_GROUPS):
            rows = _ratios(X, group)
            valid = np.isfinite(rows).all(axis=1)
            for label in (0, 1):
                _project(result, 4 * index + 2 * label, rows, valid, self.prototypes_[index, label])
        return pd.DataFrame(result, index=X.index, columns=DISTANCE_COLUMNS)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        check_is_fitted(self, "prototypes_")
        return np.asarray(DISTANCE_COLUMNS, dtype=object)
