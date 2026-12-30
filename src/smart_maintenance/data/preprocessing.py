"""数据清洗与预处理: 缺失值 / 异常值 / 编码 / 通用建模矩阵构造."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

POSITIVE_LABELS = {"pos", "positive", "yes", "true", "1"}


def category_values(values: pd.Series) -> pd.Series:
    """为缺失值保留专用标记，同时区分同名真实类别及转义前缀。"""
    text = values.astype("string")
    escaped = (text == "missing") | text.str.startswith("\\")
    return text.mask(escaped.fillna(False), "\\" + text).fillna("missing").astype(str)


def category_name(feature: str, category: str) -> str:
    """保留最后一个下划线作分隔符，避免不同字段和类别拼出同名列。"""
    return feature + "_" + category.replace("%", "%25").replace("_", "%5F")


def report_missing(df: pd.DataFrame) -> pd.Series:
    """各列缺失率 (降序)."""
    return df.isna().mean().sort_values(ascending=False)


def validate_missing_threshold(threshold: float) -> None:
    """预处理和分类器沿用同一闭区间，拒绝布尔值。"""
    numeric = isinstance(threshold, Real) and not isinstance(threshold, bool)
    if not numeric or not 0 <= threshold <= 1:
        raise ValueError("缺失率阈值必须在 [0, 1] 内")


def drop_high_missing(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """剔除缺失率超过 threshold 的列."""
    validate_missing_threshold(threshold)
    dropped = report_missing(df)
    keep = dropped[dropped <= threshold].index
    removed = set(df.columns) - set(keep)
    if removed:
        print(f"  [drop] 高缺失列 {len(removed)} 个: {sorted(removed)}")
    return df.loc[:, keep]


def clip_outliers_iqr(
    df: pd.DataFrame, columns: list[str] | None = None, k: float = 3.0
) -> pd.DataFrame:
    """IQR 截断: 数值列超出 [Q1 - k·IQR, Q3 + k·IQR] 的值截断到边界."""
    if isinstance(k, bool) or not isinstance(k, Real) or not isfinite(k) or k < 0:
        raise ValueError("四分位距倍数必须是非负有限数")
    df = df.copy()
    cols = df.select_dtypes(include=[np.number]).columns.tolist() if columns is None else columns
    for col in cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if pd.notna(iqr) and iqr > 0:
            df[col] = df[col].clip(float(q1 - k * iqr), float(q3 + k * iqr))
    return df


def binarize_target(y: pd.Series) -> pd.Series:
    """仅接受已知二分类标签，缺失或未知值直接报错。"""
    if pd.api.types.is_numeric_dtype(y):
        if not y.isin([0, 1]).all():
            raise ValueError("数值标签必须为 0 或 1")
        return y.astype(int)
    labels = y.astype("string").str.strip().str.lower()
    if not labels.isin(POSITIVE_LABELS | {"neg", "negative", "no", "false", "0"}).all():
        raise ValueError("训练或评估数据包含缺失或未知的二分类标签")
    return labels.isin(POSITIVE_LABELS).astype(int)


def build_model_matrix(
    df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]
) -> pd.DataFrame:
    """构造模型输入矩阵: 数值列中位数填充, 类别列 one-hot (未知类别归零)."""
    requested = [*numeric_cols, *categorical_cols]
    if not df.columns.is_unique or len(set(requested)) != len(requested):
        raise ValueError("输入字段不能重名或在数值列和类别列之间重复")
    numeric = df[numeric_cols].copy()
    if not numeric.empty:
        imputed = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(numeric)
        numeric = pd.DataFrame(imputed, index=df.index, columns=numeric_cols)

    categorical = df[categorical_cols].copy() if categorical_cols else pd.DataFrame(index=df.index)
    if not categorical.empty:
        cat_imputed = categorical.apply(category_values)
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=float,
            feature_name_combiner=category_name,
        )
        encoded = encoder.fit_transform(cat_imputed)
        cat_df = pd.DataFrame(encoded, index=df.index, columns=encoder.get_feature_names_out())
        return pd.concat([numeric, cat_df], axis=1, verify_integrity=True)
    return numeric


def validated_drop_columns(columns: object) -> list[str]:
    """规范排除列输入，防止单个字段名被展开成字符后静默失效。"""
    if (
        not isinstance(columns, Sequence)
        or isinstance(columns, (str, bytes))
        or any(not isinstance(name, str) or not name or name.strip() != name for name in columns)
    ):
        raise ValueError("drop_columns 必须是非空字段名组成的列表，可用空列表表示不排除")
    return list(columns)


def prepare_binary_dataset(
    df: pd.DataFrame,
    target: str,
    drop_columns: list[str] | tuple[str, ...] = (),
    missing_threshold: float = 0.5,
) -> tuple[pd.DataFrame, pd.Series]:
    """通用二分类准备: 剔除高缺失列/冗余列 → 分离目标 → 编码特征.

    Returns:
        (X, y): X 为数值+one-hot 的建模矩阵, y 为 0/1 目标.
    """
    excluded = validated_drop_columns(drop_columns)
    y = binarize_target(df[target])
    X = drop_high_missing(df.drop(columns=[target, *excluded], errors="ignore"), missing_threshold)
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    X = build_model_matrix(X, numeric_cols, categorical_cols)
    return X, y
