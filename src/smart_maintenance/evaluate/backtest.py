"""历史回测: 对比"固定基准周期"与"个性化推荐策略"的业务表现.

history 每行是一次保养/故障事件, 必需列:
    vehicle_id: 车辆 ID
    date:       事件日期
    module:     保养模块
    odometer:   事件时里程
    is_breakdown: 0=计划内保养, 1=故障(计划外)

计费口径 (Scania APS 成本矩阵):
    未到推荐周期即保养 → 不必要检查 (成本 cost_fp);
    已过推荐周期仍未保养且发生故障 → 漏检 (成本 cost_fn);
    周期内发生的故障视为不可避免, 不计成本.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, cast

import pandas as pd

from smart_maintenance.recommend.policy import ModuleSchedule, PolicyConfig, recommend

MONTH_DAYS = 30.44


@dataclass
class BacktestResult:
    """回测结果汇总 (cost_saving 为正表示个性化策略更省钱)."""

    n_vehicles: int = 0
    n_services_base: int = 0  # 基准策略保养次数
    n_services_policy: int = 0  # 个性化策略保养次数
    n_breakdowns_base: int = 0  # 漏检故障数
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
    """逐车按时间顺序模拟两种策略 (里程/时间双条件, 先到为准).

    基准策略 = 固定基准周期 (调节系数恒为 1), 个性化策略 = 按驾驶评分调节.
    """
    required = {"vehicle_id", "date", "module", "odometer", "is_breakdown"}
    missing = required - set(history.columns)
    if missing:
        raise KeyError(f"history 缺少列 {missing}")

    result = BacktestResult(n_vehicles=int(history["vehicle_id"].nunique()))
    schedule_by_module = {s.module: s for s in schedules}
    base_policy = PolicyConfig(clamp=(1.0, 1.0), population_mean_score=policy.population_mean_score)

    for _, vehicle in history.sort_values("date").groupby("vehicle_id", sort=False):
        score = float(scores.get(vehicle["vehicle_id"].iloc[0], policy.population_mean_score))
        last_service: dict[str, tuple[pd.Timestamp, float]] = {}
        for row in vehicle.itertuples(index=False):
            row = cast(Any, row)  # itertuples 行类型无法静态推断
            schedule = schedule_by_module.get(row.module)
            if schedule is None:
                continue  # 未知模块不参与计费
            last = last_service.get(row.module)
            km_since = 0.0 if last is None else max(0.0, row.odometer - last[1])
            months_since = 0.0 if last is None else (row.date - last[0]).days / MONTH_DAYS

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
    return result
