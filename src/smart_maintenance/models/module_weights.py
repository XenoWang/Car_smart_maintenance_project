"""独立随机森林实验。SHAP 输出特征贡献，尚未映射为推荐模块的系数。"""

from __future__ import annotations

from copy import copy

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

from smart_maintenance.evaluate.metrics import decision_threshold
from smart_maintenance.models.registry import BaseModel


class ModuleWeightModel(BaseModel):
    """随机森林 + SHAP 模块权重."""

    name = "module_weights"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 12,
        class_weight: str = "balanced",
        random_state: int = 42,
        warm_start: bool = True,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.random_state = random_state
        self.warm_start = warm_start
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=random_state,
            warm_start=warm_start,
            n_jobs=-1,
        )
        self._importance: dict[str, float] = {}
        self.threshold = 0.5  # 独立实验的决策阈值

    @property
    def n_estimators_trained(self) -> int:
        """当前森林中已训练的树数量 (增强训练后累加)."""
        return len(self.model.estimators_)

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: object) -> ModuleWeightModel:
        """训练模型 (从零构建森林)."""
        self._validate_single_target(X, y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("模块权重实验必须同时包含 0 和 1 两类标签")
        forest = clone(self.model).set_params(
            n_estimators=self.n_estimators, class_weight=self.class_weight
        )
        self.model = forest.fit(X, y)
        self._feature_names = X.columns.copy()
        self._importance = {}
        return self

    def incremental_fit(
        self, X: pd.DataFrame, y: pd.Series, n_estimators_add: int
    ) -> ModuleWeightModel:
        """增强训练: 在现有森林上追加 ``n_estimators_add`` 棵新树.

        需先完成一次 fit (或从产物加载); 特征 schema 与类别集合需与
        首轮训练一致. 实现原理: warm_start 模式下增加 n_estimators 后
        再 fit, sklearn 只训练新增的树.
        """
        if not hasattr(self.model, "estimators_"):
            raise RuntimeError("模型尚未训练, 无法增强训练; 请先 fit")
        self._validate_single_target(X, y)
        if (
            not self.model.warm_start
            or isinstance(n_estimators_add, bool)
            or not isinstance(n_estimators_add, (int, np.integer))
            or n_estimators_add <= 0
        ):
            raise ValueError("追加训练需要启用 warm_start 并指定正增量")
        if not X.columns.equals(self._training_columns()) or not np.array_equal(
            np.unique(y), self.model.classes_
        ):
            raise ValueError("追加训练的特征顺序和类别集合必须与原模型一致")
        # 既有树仅用于读取，隔离追加用的列表和训练参数，失败时不污染已拟合模型。
        forest = copy(self.model)
        forest.estimators_ = self.model.estimators_.copy()
        if forest.class_weight == "balanced":
            # warm_start + 'balanced' 字符串会按新批次重估权重并告警,
            # 显式传入与类别分布一致的权重字典
            weights = compute_class_weight("balanced", classes=forest.classes_, y=y)
            forest.class_weight = dict(zip(forest.classes_, weights, strict=True))
        # 两端都可能是固定宽度的 NumPy 整数，在 Python 整数域中累加。
        forest.n_estimators = int(forest.n_estimators) + int(n_estimators_add)
        self.model = forest.fit(X, y)
        self._importance = {}
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        threshold = decision_threshold(self.threshold)
        return (self.predict_proba(X)["pos"] >= threshold).astype(int).rename(None)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        if not X.columns.equals(self._training_columns()):
            raise ValueError("预测样本的特征及顺序必须与训练时一致")
        return pd.DataFrame(self.model.predict_proba(X), index=X.index, columns=["neg", "pos"])

    def _training_columns(self) -> pd.Index:
        if hasattr(self, "_feature_names"):
            return self._feature_names
        return pd.Index(self.model.feature_names_in_)  # 兼容已有的具名特征模型

    def module_weights(self, X: pd.DataFrame | None = None, sample: int = 200) -> dict[str, float]:
        """SHAP 平均绝对贡献归一化为 [0,1] 特征权重.

        Args:
            X: 用于 SHAP 解释的样本; None 时用训练集特征名构造占位样本.
            sample: SHAP 背景样本数 (限制计算量).

        Returns:
            特征名 → 权重 (和为 1).
        """
        if X is None:
            names = list(self._training_columns())
            X = pd.DataFrame(np.zeros((1, len(names))), columns=names)
        if not X.columns.equals(self._training_columns()):
            raise ValueError("解释样本的特征及顺序必须与训练时一致")
        if not isinstance(sample, (int, np.integer)) or isinstance(sample, bool) or sample < 1:
            raise ValueError("SHAP 背景样本数必须是正整数")
        # 背景由本次输入和样本数决定，不沿用上次调用的解释器。
        background = shap.utils.sample(X, sample) if len(X) > 1 else None
        values = shap.TreeExplainer(self.model, background).shap_values(X)
        if isinstance(values, list):  # 二分类返回 [负类, 正类], 取正类
            values = values[1]
        elif values.ndim == 3 and values.shape[2] == 2:
            values = values[:, :, 1]
        if values.shape != X.shape or not np.isfinite(values).all():
            raise ValueError("SHAP 贡献的形状或数值无效")
        importance = pd.Series(np.abs(values).mean(axis=0), index=X.columns)
        total = float(importance.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("没有可归一化的特征贡献")
        weights = {str(name): float(value / total) for name, value in importance.items()}
        if len(weights) != len(importance):
            raise ValueError("特征名称重复，无法唯一标识贡献权重")
        self._importance = weights
        return self._importance
