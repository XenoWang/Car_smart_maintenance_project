"""生存分析模型: CoxPH 建模"距下次保养的时间".

- ``risk_scores`` 为相对风险分，不直接给出保养建议。
- ``expected_time_to_service`` 给出从观测起点到最后一次训练事件的限制平均时间。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from smart_maintenance.evaluate.metrics import as_real_values, require_real_input
from smart_maintenance.models.registry import BaseModel


class SurvivalModel(BaseModel):
    """Cox 比例风险模型."""

    name = "survival"

    def __init__(self, penalizer: float = 0.1) -> None:
        self.penalizer = penalizer
        self.model = CoxPHSurvivalAnalysis(alpha=penalizer)
        self._time_grid: np.ndarray | None = None

    def fit(
        self, X: pd.DataFrame, y: np.ndarray | pd.DataFrame, **kwargs: object
    ) -> SurvivalModel:
        """训练 CoxPH.

        Args:
            X: 特征矩阵.
            y: 结构化数组或表，包含以天为单位的数值 duration（或 duration_days）和 event。
               两种时间列同时提供时，逐行数值须一致。
               event=1 表示观察到保养发生, 0 表示删失.
        """
        self._validate_training_rows(X, y)
        fields = y.columns if isinstance(y, pd.DataFrame) else y.dtype.names or ()
        duration_name = "duration" if "duration" in fields else "duration_days"
        if "event" not in fields or duration_name not in fields:
            raise ValueError("生存目标必须包含 event 和 duration 或 duration_days")
        events = require_real_input(y["event"], "event")
        durations = as_real_values(y[duration_name], "观测时间")
        if "duration" in fields and "duration_days" in fields:
            days = as_real_values(y["duration_days"], "观测时间")
            if not np.array_equal(durations, days):
                raise ValueError("生存目标的 duration 与 duration_days 不一致")
        if events.ndim != 1 or pd.isna(events).any() or not np.isin(events, [0, 1]).all():
            raise ValueError("event 必须为布尔值或 0/1")
        if durations.ndim != 1 or not np.isfinite(durations).all() or (durations < 0).any():
            raise ValueError("观测时间必须是非负有限数")
        y_arr = Surv.from_arrays(events.astype(bool), durations, name_time="duration")
        self.model = clone(self.model).fit(X, y_arr)
        self._feature_names = X.columns.copy()
        self._time_grid = np.unique(y_arr["duration"][y_arr["event"]])
        return self

    def risk_scores(self, X: pd.DataFrame) -> pd.Series:
        """风险分 (越高越需尽快保养)."""
        self._validate_prediction_columns(X)
        return pd.Series(self.model.predict(X), index=X.index)

    def expected_time_to_service(self, X: pd.DataFrame) -> pd.Series:
        """积分区间为 [0, 最后一次训练事件时间]，不外推尾部或推断当前车龄。"""
        if self._time_grid is None or len(self._time_grid) == 0:
            raise RuntimeError("模型未训练或训练集无事件样本")
        self._validate_prediction_columns(X)
        # 首个事件前生存概率为 1，此后按每个事件发生后的阶梯高度积分。
        grid = self._time_grid
        widths = np.diff(grid)
        values = [
            float(grid[0] + np.dot(widths, [fn(t) for t in grid[:-1]]))
            for fn in self.model.predict_survival_function(X)
        ]
        return pd.Series(values, index=X.index)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return self.risk_scores(X)
