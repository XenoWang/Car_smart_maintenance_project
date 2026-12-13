"""模型统一接口与持久化."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import pandas as pd

from smart_maintenance.utils.io import load_artifact, save_artifact


class BaseModel(ABC):
    """所有模型实现统一的 fit / predict / predict_proba / save / load 接口."""

    name: str = "base"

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
