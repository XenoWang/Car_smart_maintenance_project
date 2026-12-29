"""离线保养周期规则演示，不用于实际保养决策。

演示公式:

    T_i = T_base,i × clamp(1 + β_i × (s − s̄), 0.7, 1.3)

- ``s``  用户驾驶行为评分 (0-1, 越高驾驶越温和、对车辆损耗越小)
- ``s̄``  全体用户平均评分: 驾驶优于平均 → 周期延长, 劣于平均 → 周期缩短
- ``β_i`` 模块 i 的手工示例参数
- 安全件不允许放宽，系数上限取配置上限与 1.0 的较小值

触发条件: 里程与时间**双条件, 先到为准**.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import pandas as pd


def _finite(value: float) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


@dataclass(frozen=True)
class ModuleSchedule:
    """单个保养模块的基准周期与约束."""

    module: str
    base_interval_km: float  # 基准里程周期 (km)
    base_interval_months: float  # 基准时间周期 (月)
    beta: float = 0.5  # 驾驶行为敏感度
    safety_floor: bool = False  # 安全件: 不允许放宽周期


@dataclass(frozen=True)
class PolicyConfig:
    """策略全局配置."""

    clamp: tuple[float, float] = (0.7, 1.3)
    population_mean_score: float = 0.5


@dataclass(frozen=True)
class Recommendation:
    """单模块保养推荐结果."""

    module: str
    adjusted_interval_km: float
    adjusted_interval_months: float
    factor: float
    km_since_service: float
    months_since_service: float
    due: bool
    due_reason: str  # "km" | "months" | ""


# 仅供公式演示，未按特定车型手册校验。
DEFAULT_SCHEDULES: tuple[ModuleSchedule, ...] = (
    ModuleSchedule("engine_oil", 10000, 12, beta=0.6),
    ModuleSchedule("oil_filter", 10000, 12, beta=0.4),
    ModuleSchedule("air_filter", 20000, 24, beta=0.3),
    ModuleSchedule("cabin_filter", 20000, 12, beta=0.2),
    ModuleSchedule("brake_fluid", 40000, 24, beta=0.2, safety_floor=True),
    ModuleSchedule("spark_plugs", 40000, 48, beta=0.3),
    ModuleSchedule("timing_belt", 80000, 60, beta=0.0, safety_floor=True),
    ModuleSchedule("tire_rotation", 10000, 12, beta=0.5),
)


def adjustment_factor(
    beta: float,
    score: float,
    population_mean: float,
    clamp: tuple[float, float] = (0.7, 1.3),
    safety_floor: bool = False,
) -> float:
    """计算周期调节系数, 并约束在安全区间内.

    Args:
        beta: 模块敏感度, 越大受驾驶行为影响越强.
        score: 用户驾驶评分 (0-1, 越大越温和).
        population_mean: 全体平均分, 高于平均则延长周期.
        clamp: 系数上下限, 防止周期被调节到无物理意义的程度.
        safety_floor: 安全件系数上限为 1.0 (只缩短不延长).

    Returns:
        调节系数, 乘在基准周期上.
    """
    if not isinstance(safety_floor, bool):
        raise ValueError("安全件周期限制必须是布尔值")
    if not _finite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"score 必须在 [0,1] 内, 收到 {score}")
    if not _finite(population_mean) or not 0.0 <= population_mean <= 1.0:
        raise ValueError("平均评分必须在 [0,1] 内")
    if not _finite(beta) or beta < 0:
        raise ValueError("beta 必须是非负有限数")
    if len(clamp) != 2 or not all(_finite(v) and v > 0 for v in clamp):
        raise ValueError("周期系数区间必须包含两个有限正数")
    lower, upper = float(clamp[0]), float(clamp[1])
    if safety_floor:
        upper = min(1.0, upper)
    if lower > upper:
        raise ValueError("周期系数下限超过允许的上限")
    # 评分可能来自 NumPy 无符号列，先转为 Python 浮点数再相减以保留差值方向。
    factor = 1.0 + float(beta) * (float(score) - float(population_mean))
    return min(max(factor, lower), upper)


def recommend(
    schedule: ModuleSchedule,
    score: float,
    policy: PolicyConfig,
    km_since_service: float,
    months_since_service: float,
) -> Recommendation:
    """按里程/时间双条件 (先到为准) 生成单模块保养推荐.

    Args:
        schedule: 模块基准周期.
        score: 用户驾驶评分.
        policy: 策略配置.
        km_since_service: 距上次保养里程 (km).
        months_since_service: 距上次保养月数.

    Returns:
        推荐结果, ``due=True`` 表示到达保养点, ``due_reason`` 说明触发条件.
    """
    if not isinstance(schedule.module, str) or not schedule.module.strip():
        raise ValueError("保养模块名必须是非空字符串")
    if not all(_finite(v) and v >= 0 for v in (km_since_service, months_since_service)):
        raise ValueError("距上次保养的里程和月数必须是非负有限数")
    if not all(
        _finite(v) and v > 0 for v in (schedule.base_interval_km, schedule.base_interval_months)
    ):
        raise ValueError("基准里程和月数必须是有限正数")
    factor = adjustment_factor(
        beta=schedule.beta,
        score=score,
        population_mean=policy.population_mean_score,
        clamp=policy.clamp,
        safety_floor=schedule.safety_floor,
    )
    adj_km = schedule.base_interval_km * factor
    adj_months = schedule.base_interval_months * factor
    if not all(isfinite(v) and v > 0 for v in (adj_km, adj_months)):
        raise ValueError("调整后的周期必须是有限正数")
    due_km = km_since_service >= adj_km
    due_months = months_since_service >= adj_months
    due = due_km or due_months
    reason = "km" if due_km else ("months" if due_months else "")
    return Recommendation(
        module=schedule.module,
        adjusted_interval_km=adj_km,
        adjusted_interval_months=adj_months,
        factor=factor,
        km_since_service=km_since_service,
        months_since_service=months_since_service,
        due=due,
        due_reason=reason,
    )


def build_recommendation_table(
    schedules: tuple[ModuleSchedule, ...],
    scores: list[float],
    policy: PolicyConfig,
    km_since_service: float = 0.0,
    months_since_service: float = 0.0,
) -> pd.DataFrame:
    """为不同驾驶评分生成分模块推荐周期对照表 (演示/报表用途)."""
    if not schedules or not scores:
        raise ValueError("演示表至少需要一个模块和一项评分")
    if len(set(scores)) != len(scores) or len({s.module for s in schedules}) != len(schedules):
        raise ValueError("演示表的模块和评分不能重复")
    rows = []
    for score in scores:
        for sch in schedules:
            rec = recommend(sch, score, policy, km_since_service, months_since_service)
            rows.append(
                {
                    "score": score,
                    "module": rec.module,
                    "base_km": sch.base_interval_km,
                    "base_months": sch.base_interval_months,
                    "beta": sch.beta,
                    "safety_floor": sch.safety_floor,
                    "factor": rec.factor,
                    "adjusted_km": rec.adjusted_interval_km,
                    "adjusted_months": rec.adjusted_interval_months,
                    "due": rec.due,
                    "due_reason": rec.due_reason,
                }
            )
    return pd.DataFrame(rows)
