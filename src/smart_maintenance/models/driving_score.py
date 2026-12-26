"""驾驶行为评分模型.

岭回归学习行为特征与"磨损指数"(领域规则合成)之间的线性映射,
输出经 min-max 归一化后取反 → 0-1 温和度评分 (越高驾驶越温和、对车辆损耗越小).

说明: 真实项目中可用 UAH-DriveSet 等带标签数据替换领域规则目标,
并借助岭回归的 L2 正则得到稳定、可解释的评分系数.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from smart_maintenance.data.features import wear_index
from smart_maintenance.evaluate.metrics import as_real_values
from smart_maintenance.models.registry import BaseModel


class DrivingScoreModel(BaseModel):
    """岭回归车辆使用评分。车辆汇总数据不标识具体驾驶员。"""

    name = "driving_score"

    def __init__(self, alpha: float = 1.0, random_state: int = 42) -> None:
        self.alpha = alpha
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha, random_state=random_state)
        self._target_min = 0.0
        self._target_max = 1.0

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None, **kwargs: object
    ) -> DrivingScoreModel:
        """训练评分模型.

        Args:
            X: build_driving_features 输出的车辆级行为特征.
            y: 回归目标; 缺省时用领域规则合成的磨损指数.
        """
        target = wear_index(X) if y is None else y
        self._validate_single_target(X, target)
        values = as_real_values(target, "磨损目标")
        low, high = float(values.min()), float(values.max())
        if not np.isfinite(high - low) or high - low <= 1e-9:
            raise ValueError("磨损目标必须有限且有差异，无法用常量目标评分")
        # 新样本拟合失败时，原模型必须继续使用原来的标准化参数。
        scaler = clone(self.scaler)
        model = clone(self.model).fit(scaler.fit_transform(X), values)
        self.scaler, self.model = scaler, model
        self._feature_names = X.columns.copy()
        self._target_min, self._target_max = low, high
        return self

    def score(self, X: pd.DataFrame) -> pd.Series:
        """输出 0-1 温和度评分 (磨损指数归一化后取反)."""
        self._validate_prediction_columns(X)
        x_scaled = self.scaler.transform(X)
        raw = pd.Series(self.model.predict(x_scaled), index=X.index)
        span = self._target_max - self._target_min
        if not np.isfinite(span) or span <= 1e-9:
            raise ValueError("目标范围无效，无法评分")
        norm = (raw - self._target_min) / span
        return (1 - norm).clip(0, 1)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """predict 即评分输出."""
        return self.score(X)
