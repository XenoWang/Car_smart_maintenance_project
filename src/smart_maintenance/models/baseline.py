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

from smart_maintenance.data.features import selected_columns
from smart_maintenance.data.preprocessing import category_name, category_values


class BaselineFeatures(TransformerMixin, BaseEstimator):
    def __init__(
        self, missing_threshold: float, min_variance: float, corr_threshold: float
    ) -> None:
        self.missing_threshold = missing_threshold
        self.min_variance = min_variance
        self.corr_threshold = corr_threshold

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
        if not 0 <= self.missing_threshold <= 1:
            raise ValueError("缺失率阈值必须在 [0, 1] 内")
        missing = X.isna().mean()
        columns = X.columns[(missing <= self.missing_threshold) & (missing < 1)]
        if not len(columns):
            raise ValueError("训练折经过筛选后没有可用特征")
        numeric = X.loc[:, columns].select_dtypes(include="number").columns
        numeric_mask = columns.isin(numeric)
        categories = columns[~numeric_mask].tolist()
        # 整数列名可能与列位置不同，用掩码选择当前训练折的列。
        encoder = ColumnTransformer(
            [
                ("numeric", SimpleImputer(strategy="median"), numeric_mask),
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
        # cross_val_predict 传入按训练折行顺序排列的数组，相关性计算按索引对齐。
        labels = pd.Series(np.asarray(y), index=X.index)
        selected = selected_columns(encoded, labels, self.corr_threshold, self.min_variance)
        if not selected:
            raise ValueError("训练折经过筛选后没有可用特征")
        # 拟合与筛选全部成功后再替换上一版输入契约和编码器。
        self.input_columns_ = columns
        self.category_columns_ = categories
        self.escape_categories_ = True
        self.encoder_ = encoder
        self.selected_columns_ = selected
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = self._inputs(
            X, self.input_columns_, self.category_columns_, getattr(self, "escape_categories_", False)
        )
        return self.encoder_.transform(frame).loc[:, self.selected_columns_]


@dataclass
class ClassificationBaseline:
    """训练产物接受原始字段，列重排和额外字段不改变其决策。"""

    estimator: Pipeline
    threshold: float

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(self.estimator.predict_proba(X), index=X.index, columns=["neg", "pos"])

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return (self.predict_proba(X)["pos"] >= self.threshold).astype(int).rename(None)
