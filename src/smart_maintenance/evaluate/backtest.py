"""离线演示，同一批已发生的事件按两套周期规则分别计分。

history 每行是一次保养/故障事件, 必需列:
    vehicle_id: 车辆 ID
    date:       事件日期
    module:     保养模块
    odometer:   事件时里程
    is_breakdown: 0=计划内保养, 1=故障(计划外)

历史规则沿用两个示例权重，未到期保养计 cost_fp，到期后发生故障计 cost_fn。
每个模块首次出现时按零间隔处理。调整周期就可能改变同一故障是否计分。
两套规则共用历史保养记录，无法据此推断避免了多少故障或节省了多少费用。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from typing import Any, cast

import pandas as pd

from smart_maintenance.evaluate.metrics import require_real_input
from smart_maintenance.recommend.policy import ModuleSchedule, PolicyConfig, recommend

MONTH_DAYS = 30.44


@dataclass
class BacktestResult:
    """保留历史字段名。cost_saving 表示基准罚分减演示罚分，单位为分。"""

    n_vehicles: int = 0
    n_services_base: int = 0  # 该规则下已到期的历史保养次数
    n_services_policy: int = 0
    n_breakdowns_base: int = 0  # 该规则下已到期的历史故障次数
    n_breakdowns_policy: int = 0
    cost_base: float = 0.0
    cost_policy: float = 0.0

    @property
    def cost_saving(self) -> float:
        return self.cost_base - self.cost_policy

    def to_dict(self) -> dict[str, float | int]:
        d = asdict(self)
        d["cost_saving"] = self.cost_saving
        return d


def run_backtest(
    history: pd.DataFrame,
    schedules: tuple[ModuleSchedule, ...],
    scores: pd.Series,
    policy: PolicyConfig,
    cost_fp: float = 10.0,
    cost_fn: float = 500.0,
) -> BacktestResult:
    """逐车按时间顺序回放，使用观察期开始前已知的每车固定评分。

    本接口无法校验评分生成时间。不得将观察期末汇总分用于评估期初决策。
    """
    required = {"vehicle_id", "date", "module", "odometer", "is_breakdown"}
    if not history.columns.is_unique:
        raise ValueError("历史事件不能包含重名列")
    missing = required - set(history.columns)
    if missing:
        raise KeyError(f"history 缺少列 {missing}")

    if not all(
        isinstance(v, Real) and not isinstance(v, bool) and isfinite(v) and v >= 0
        for v in (cost_fp, cost_fn)
    ):
        raise ValueError("演示罚分必须是非负有限数")
    # 避免 NumPy 低精度标量把逐项累加也限制在原始精度。
    cost_fp, cost_fn = float(cost_fp), float(cost_fn)
    if not scores.index.is_unique:
        raise ValueError("每辆车只能提供一项期初评分")
    for column in ("vehicle_id", "module"):
        identifiers = history[column]
        if identifiers.isna().any() or any(
            isinstance(value, str) and not value.strip() for value in identifiers
        ):
            raise ValueError("车辆和模块标识不能为空")
    if any(not isinstance(s.module, str) or not s.module.strip() for s in schedules):
        raise ValueError("保养模块名必须是非空字符串")
    schedule_by_module = {s.module: s for s in schedules}
    if len(schedule_by_module) != len(schedules):
        raise ValueError("保养模块不能重复")
    events = history.loc[history["module"].isin(schedule_by_module)].copy()
    result = BacktestResult(n_vehicles=int(events["vehicle_id"].nunique()))
    if events.empty:
        return result
    # 数字日期会被 pandas 解读为纳秒，导致相隔数月的事件看起来发生在同一天。
    if events["date"].map(lambda value: isinstance(value, Real)).any():
        raise ValueError("事件日期请使用日期对象或日期字符串，不接受无单位数字")
    events["date"] = pd.to_datetime(events["date"], errors="raise")
    require_real_input(events["is_breakdown"], "故障标记")
    if events["date"].isna().any() or not events["is_breakdown"].isin([0, 1]).all():
        raise ValueError("事件日期不能为空，故障标记必须是 0 或 1")
    require_real_input(events["odometer"], "里程表读数")
    if events["odometer"].map(lambda value: isinstance(value, bool)).any():
        raise ValueError("里程表读数不能是布尔值")
    events["odometer"] = pd.to_numeric(events["odometer"], errors="raise")
    if events["odometer"].isna().any() or not events["odometer"].map(
        lambda km: isfinite(km) and km >= 0
    ).all():
        raise ValueError("里程表读数必须是非负有限数")
    base_policy = PolicyConfig(clamp=(1.0, 1.0), population_mean_score=policy.population_mean_score)

    ordered = events.sort_values("date", kind="stable")
    for vehicle_id, vehicle in ordered.groupby("vehicle_id", sort=False, observed=True):
        if vehicle_id not in scores.index:
            raise ValueError("缺少参与回放车辆的期初评分")
        raw_score = scores.at[vehicle_id]
        if not isinstance(raw_score, Real) or isinstance(raw_score, bool):
            raise ValueError("车辆期初评分必须是实数")
        score = float(raw_score)
        if not vehicle["odometer"].is_monotonic_increasing:
            raise ValueError("同一车辆的里程表读数不能回退")
        last_service: dict[str, tuple[pd.Timestamp, float]] = {}
        for row in vehicle.itertuples(index=False):
            row = cast(Any, row)  # itertuples 行类型无法静态推断
            schedule = schedule_by_module[row.module]
            last = last_service.get(row.module)
            km_since = 0.0 if last is None else row.odometer - last[1]
            months_since = (
                0.0 if last is None else (row.date - last[0]) / pd.Timedelta(days=MONTH_DAYS)
            )

            rec_policy = recommend(schedule, score, policy, km_since, months_since)
            rec_base = recommend(schedule, score, base_policy, km_since, months_since)

            if row.is_breakdown:
                if rec_policy.due:
                    result.n_breakdowns_policy += 1
                    result.cost_policy += cost_fn
                if rec_base.due:
                    result.n_breakdowns_base += 1
                    result.cost_base += cost_fn
            else:
                if rec_policy.due:
                    result.n_services_policy += 1
                else:
                    result.cost_policy += cost_fp  # 未到周期即保养
                if rec_base.due:
                    result.n_services_base += 1
                else:
                    result.cost_base += cost_fp
                last_service[row.module] = (row.date, row.odometer)
    if not isfinite(result.cost_base) or not isfinite(result.cost_policy):
        raise ValueError("累计演示罚分超出可表示的数值范围")
    return result
