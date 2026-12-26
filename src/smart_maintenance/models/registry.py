"""模型统一接口与持久化."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smart_maintenance.utils.io import load_artifact, save_artifact


class BaseModel(ABC):
    """所有模型实现统一的 fit / predict / predict_proba / save / load 接口."""

    name: str = "base"

    @staticmethod
    def _validate_training_rows(X: pd.DataFrame, y: object) -> None:
        """有行标识的目标必须逐行匹配，不能让下游数组转换丢失配对信息。"""
        if not X.columns.is_unique:
            raise ValueError("训练特征不能包含重名列")
        if isinstance(y, (pd.Series, pd.DataFrame)) and not X.index.equals(y.index):
            raise ValueError("训练目标的索引及顺序必须与特征一致")

    def _validate_prediction_columns(self, X: pd.DataFrame) -> None:
        """补充检查整数列名。没有保存列名的旧模型仍由原估计器校验。"""
        columns = getattr(self, "_feature_names", None)
        if columns is not None and not X.columns.equals(columns):
            raise ValueError("预测样本的特征及顺序必须与训练时一致")

    @staticmethod
    def _validate_single_target(X: pd.DataFrame, y: object) -> None:
        """单输出模型不能把多列标签交给支持多输出的底层估计器。"""
        BaseModel._validate_training_rows(X, y)
        values = np.asarray(y)
        if values.ndim != 1 or not len(values) or len(values) != len(X):
            raise ValueError("训练目标必须是与样本等长的非空一维序列")

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Any, **kwargs: Any) -> BaseModel:
        """训练模型, 返回 self 以支持链式调用."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """输出预测 (分类为 0/1, 回归/评分为连续值)."""

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """输出各类别概率 (仅分类模型实现)."""
        raise NotImplementedError(f"{type(self).__name__} 不支持概率输出")

    def save(self, path: Path | str) -> None:
        save_artifact(self, path)

    @classmethod
    def load(cls, path: Path | str) -> BaseModel:
        model = load_artifact(path)
        if not isinstance(model, cls):
            raise TypeError(f"模型类型不匹配，期望 {cls.__name__}，实际 {type(model).__name__}")
        return model
