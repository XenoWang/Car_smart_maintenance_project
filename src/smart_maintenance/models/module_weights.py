"""车型模块权重模型.

随机森林预测"是否需要保养", SHAP 解释得到各特征对保养需求的贡献权重,
再按业务模块 (发动机/制动/轮胎/电瓶...) 对特征分组聚合为 β 系数, 输入推荐策略.

TODO: 特征 → 模块分组映射表 (结合车型手册与 SHAP 权重标定).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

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
        self._explainer: shap.TreeExplainer | None = None
        self._importance: dict[str, float] = {}
        self.threshold = 0.5  # 决策阈值, 流水线中按成本矩阵在 CV 上调优

    @property
    def n_estimators_trained(self) -> int:
        """当前森林中已训练的树数量 (增强训练后累加)."""
        return len(self.model.estimators_)

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: object) -> ModuleWeightModel:
        """训练模型 (从零构建森林)."""
        self.model.fit(X, y)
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
        if self.model.class_weight == "balanced":
            # warm_start + 'balanced' 字符串会按新批次重估权重并告警,
            # 显式传入与类别分布一致的权重字典
            weights = compute_class_weight("balanced", classes=self.model.classes_, y=y)
            self.model.class_weight = dict(zip(self.model.classes_, weights, strict=True))
        self.model.n_estimators += n_estimators_add
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return (self.predict_proba(X)["pos"] >= self.threshold).astype(int).rename(None)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(self.model.predict_proba(X), index=X.index, columns=["neg", "pos"])

    def module_weights(self, X: pd.DataFrame | None = None, sample: int = 200) -> dict[str, float]:
        """SHAP 平均绝对贡献归一化为 [0,1] 特征权重.

        Args:
            X: 用于 SHAP 解释的样本; None 时用训练集特征名构造占位样本.
            sample: SHAP 背景样本数 (限制计算量).

        Returns:
            特征名 → 权重 (和为 1).
        """
        if X is None:
            names = list(self.model.feature_names_in_)
            X = pd.DataFrame(np.zeros((1, len(names))), columns=names)
        if self._explainer is None:
            try:
                background = shap.utils.sample(X, sample)
            except AttributeError:  # 旧版 shap
                background = X
            self._explainer = shap.TreeExplainer(self.model, background)
        values = self._explainer.shap_values(X)
        if isinstance(values, list):  # 二分类返回 [负类, 正类], 取正类
            values = values[1]
        importance = pd.Series(np.abs(values).mean(axis=0), index=X.columns)
        self._importance = (importance / importance.sum()).to_dict()
        return self._importance
