"""在训练折上拟合原始表到分类器的完整变换，并保存同一决策规则。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from smart_maintenance.data.aps_features import bin_names, histogram_features
from smart_maintenance.data.features import selected_columns
from smart_maintenance.data.preprocessing import (
    category_name,
    category_values,
    validate_missing_threshold,
)
from smart_maintenance.evaluate.metrics import decision_threshold, require_real_input


class BaselineFeatures(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        missing_threshold: float,
        min_variance: float,
        corr_threshold: float,
        *,
        add_indicator: bool = False,
        histogram_groups: tuple[str, ...] = (),
        native_missing: bool = False,
    ) -> None:
        self.missing_threshold = missing_threshold
        self.min_variance = min_variance
        self.corr_threshold = corr_threshold
        self.add_indicator = add_indicator
        self.histogram_groups = histogram_groups
        self.native_missing = native_missing

    def __setstate__(self, state: dict[str, object]) -> None:
        # 旧产物反序列化不会调用构造器，补齐新增参数供 get_params、克隆及重拟合使用。
        state.setdefault("add_indicator", False)
        state.setdefault("histogram_groups", ())
        state.setdefault("native_missing", False)
        super().__setstate__(state)

    @staticmethod
    def _inputs(
        X: pd.DataFrame, columns: pd.Index, categories: list[str], escape: bool
    ) -> pd.DataFrame:
        if not X.columns.is_unique:
            raise ValueError("分类输入包含重名字段")
        absent = columns.difference(X.columns)
        if len(absent):
            raise ValueError(f"缺少分类输入字段: {list(absent)}")
        frame = X.loc[:, columns].copy()
        # 按训练时的分列契约处理单条预测。全部为 pd.NA 的数值列可能被推断成 object。
        for name, dtype in frame.dtypes.items():
            if name not in categories and dtype.kind in "OcMm":
                raw = require_real_input(frame[name], "分类数值输入")
                frame[name] = np.where(pd.isna(raw), np.nan, raw).astype(float)
        for col in categories:
            if escape:
                frame[col] = category_values(frame[col])
            else:  # 老模型仍沿用拟合时的类别编码。
                frame[col] = frame[col].astype("string").fillna("missing").astype(str)
        return frame

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> BaselineFeatures:
        if not X.columns.is_unique:
            raise ValueError("分类输入包含重名字段")
        if isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError("分类标签索引必须与训练样本一致")
        target = require_real_input(y, "分类标签")
        if target.ndim != 1 or not target.size or len(target) != len(X):
            raise ValueError("分类标签必须是与样本等长的非空一维序列")
        if pd.isna(target).any() or not np.isin(target, [0, 1]).all():
            raise ValueError("分类标签必须为 0 或 1")
        validate_missing_threshold(self.missing_threshold)
        raw = X.columns
        derived: list[str] = []
        if self.histogram_groups:
            extra = histogram_features(X, self.histogram_groups)
            derived = extra.columns.tolist()
            X = pd.concat([X, extra], axis=1, verify_integrity=True)
        missing = X.isna().mean()
        columns = X.columns[(missing <= self.missing_threshold) & (missing < 1)]
        if not len(columns):
            raise ValueError("训练折经过筛选后没有可用特征")
        retained = X.loc[:, columns]
        numeric_mask = columns.isin(retained.select_dtypes(include="number").columns)
        for i, (name, dtype) in enumerate(retained.dtypes.items()):
            if pd.api.types.is_object_dtype(dtype):
                numeric_mask[i] = pd.api.types.infer_dtype(retained[name], skipna=True) in {
                    "integer",
                    "floating",
                    "mixed-integer-float",
                    "decimal",
                }
        numeric = columns[numeric_mask]
        categories = columns[~numeric_mask].tolist()
        if self.native_missing and (categories or self.add_indicator or derived):
            raise ValueError("原生缺失对照只接受原始数值字段")
        # 整数列名可能与列位置不同，用掩码选择当前训练折的列。
        encoder = ColumnTransformer(
            [
                (
                    "numeric",
                    SimpleImputer(strategy="median", add_indicator=self.add_indicator),
                    numeric_mask,
                ),
                (
                    "category",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        feature_name_combiner=category_name,
                    ),
                    ~numeric_mask,
                ),
            ]
        ).set_output(transform="pandas")
        encoded = encoder.fit_transform(self._inputs(X, columns, categories, escape=True))
        if not encoded.columns.is_unique:
            raise ValueError("原始字段与编码后的特征名称冲突")
        if self.add_indicator and derived and len(numeric):
            # 仅删除填充器实际追加的衍生标记，不能按名字误删同名原始列。
            indicator = encoder.named_transformers_["numeric"].indicator_
            keep = np.ones(encoded.shape[1], dtype=bool)
            for offset, source in enumerate(indicator.features_):
                if numeric[source] in derived:
                    keep[len(numeric) + offset] = False
            encoded = encoded.iloc[:, keep]
        # cross_val_predict 传入按训练折行顺序排列的数组，相关性计算按索引对齐。
        labels = pd.Series(target, index=X.index)
        selected = selected_columns(encoded, labels, self.corr_threshold, self.min_variance)
        if not selected:
            raise ValueError("训练折经过筛选后没有可用特征")
        # 拟合与筛选全部成功后再替换上一版输入契约和编码器。
        required_bins = [name for group in self.histogram_groups for name in bin_names(group)]
        self.input_columns_ = raw[raw.isin(columns) | raw.isin(required_bins)]
        self.retained_columns_ = columns
        self.histogram_groups_ = self.histogram_groups
        self.native_missing_ = self.native_missing
        self.derived_columns_ = derived
        self.encoded_columns_ = encoded.columns.tolist()
        self.category_columns_ = categories
        self.escape_categories_ = True
        self.encoder_ = encoder
        self.selected_columns_ = selected
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        groups = getattr(self, "histogram_groups_", ())
        if groups:
            # 不信任调用方提供的衍生列，始终从模型依赖的原始字段重新生成。
            extra = histogram_features(X, groups)
            X = pd.concat([X.drop(columns=self.derived_columns_, errors="ignore"), extra], axis=1)
        frame = self._inputs(
            X,
            getattr(self, "retained_columns_", self.input_columns_),
            self.category_columns_,
            getattr(self, "escape_categories_", False),
        )
        if getattr(self, "native_missing_", False):
            # 筛选仍基于训练折中位数矩阵。仅在选列完成后把缺失交还给树处理。
            # _inputs 已按训练时的原始列重排。整数列名的编码名由列位置决定。
            raw = require_real_input(frame, "原生缺失输入")
            if raw.dtype.kind == "O":
                # 单条预测时只含 pd.NA 的字段常被推断为 object，不能直接转浮点。
                raw = np.where(pd.isna(raw), np.nan, raw)
            numeric = pd.DataFrame(raw, index=frame.index, columns=self.encoded_columns_, dtype=float)
            return numeric.loc[:, self.selected_columns_]
        return self.encoder_.transform(frame).loc[:, self.selected_columns_]


@dataclass
class ClassificationBaseline:
    """训练产物接受原始字段，列重排和额外字段不改变其决策。"""

    estimator: Pipeline
    threshold: float

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        # 提升树可输出 float32，先扩展到 float64 以便 CSV 往返时保留阈值边界。
        return pd.DataFrame(
            self.estimator.predict_proba(X), index=X.index, columns=["neg", "pos"], dtype=float
        )

    def predict_with_probability(self, X: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """在一次推理中返回正类概率和对应的阈值决策。"""
        threshold = decision_threshold(self.threshold)
        positive = self.predict_proba(X)["pos"]
        return positive, (positive >= threshold).astype(int).rename(None)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.predict_with_probability(X)[1]
