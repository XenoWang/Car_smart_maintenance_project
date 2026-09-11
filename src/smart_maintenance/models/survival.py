"""生存分析模型: CoxPH 建模"距下次保养的时间".

- ``risk_scores``: 风险分 (越高越需尽快保养), 可直接映射到推荐周期.
- ``expected_time_to_service``: 期望剩余时间 = 生存曲线下面积.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sksurv.linear_model import CoxPHSurvivalAnalysis

from smart_maintenance.models.registry import BaseModel


class SurvivalModel(BaseModel):
    """Cox 比例风险模型."""

    name = "survival"

    def __init__(self, penalizer: float = 0.1) -> None:
        self.penalizer = penalizer
        self.model = CoxPHSurvivalAnalysis(alpha=penalizer)
        self._time_grid: np.ndarray | None = None

    def fit(
        self, X: pd.DataFrame, y: pd.Series | pd.DataFrame, **kwargs: object
    ) -> SurvivalModel:
        """训练 CoxPH.

        Args:
            X: 特征矩阵.
            y: 结构化数组 [(duration_days, event)] 或 DataFrame(duration, event);
               event=1 表示观察到保养发生, 0 表示删失.
        """
        if isinstance(y, pd.DataFrame):
            y_arr: np.ndarray = np.array(
                [(d, e) for d, e in zip(y.iloc[:, 0], y.iloc[:, 1], strict=True)],
                dtype=[("duration", float), ("event", bool)],
            )
        else:
            y_arr = y.to_numpy()  # Series 已为结构化 dtype
        self.model.fit(X, y_arr)
        self._time_grid = np.unique(y_arr["duration"][y_arr["event"]])
        return self

    def risk_scores(self, X: pd.DataFrame) -> pd.Series:
        """风险分 (越高越需尽快保养)."""
        return pd.Series(self.model.predict(X), index=X.index)

    def expected_time_to_service(self, X: pd.DataFrame) -> pd.Series:
        """期望剩余保养时间: 对生存函数在训练时间网格上积分."""
        if self._time_grid is None or len(self._time_grid) == 0:
            raise RuntimeError("模型未训练或训练集无事件样本")
        time_grid = self._time_grid  # 局部变量便于类型收窄
        surv_funcs = self.model.predict_survival_function(X)
        values = [
            float(np.trapezoid([fn(t) for t in time_grid], time_grid)) for fn in surv_funcs
        ]
        return pd.Series(values, index=X.index)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.risk_scores(X)
