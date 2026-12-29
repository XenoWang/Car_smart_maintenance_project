"""推荐策略核心公式的单元测试."""

from __future__ import annotations

import numpy as np
import pytest

from smart_maintenance.recommend.policy import (
    ModuleSchedule,
    PolicyConfig,
    adjustment_factor,
    build_recommendation_table,
    recommend,
)

POLICY = PolicyConfig()


def test_demo_rejects_ambiguous_module_or_safety_switch() -> None:
    with pytest.raises(ValueError, match="模块名"):
        recommend(ModuleSchedule("  ", 1000, 12), 0.8, POLICY, 0, 0)
    for bad in ("false", None, 0):
        with pytest.raises(ValueError, match="布尔"):
            adjustment_factor(0.5, 0.9, 0.5, safety_floor=bad)


def test_gentle_driver_extends_interval() -> None:
    """温和驾驶 (0.9 > 平均 0.5) 应延长周期."""
    assert adjustment_factor(0.5, 0.9, 0.5) > 1.0


def test_aggressive_driver_shortens_interval() -> None:
    """激进驾驶应缩短周期."""
    assert adjustment_factor(0.5, 0.1, 0.5) < 1.0


def test_unsigned_scores_preserve_direction_and_clamp_before_recommendation() -> None:
    low, high = np.uint8(0), np.uint8(1)
    # 0 - 1 应为 -1。回绕到 255 会错误地把低分车辆的保养周期延长。
    assert adjustment_factor(0.25, low, high) == 0.75
    assert adjustment_factor(0.25, high, low) == 1.25
    assert adjustment_factor(np.uint8(2), low, high) == 0.7
    assert adjustment_factor(np.uint8(2), high, low) == 1.3
    assert adjustment_factor(np.uint8(2), high, low, safety_floor=True) == 1.0
    schedule = ModuleSchedule("demo", 10000, 12, beta=0.25)
    result = recommend(schedule, low, PolicyConfig(population_mean_score=high), 7500, 0)
    assert result.adjusted_interval_km == 7500 and result.adjusted_interval_months == 9
    assert result.due and result.due_reason == "km"


def test_average_driver_unchanged() -> None:
    assert adjustment_factor(0.5, 0.5, 0.5) == pytest.approx(1.0)


def test_clamp_bounds() -> None:
    """极端 β 也不得越界."""
    assert adjustment_factor(10.0, 0.0, 0.5) == pytest.approx(0.7)
    assert adjustment_factor(10.0, 1.0, 0.5) == pytest.approx(1.3)


def test_safety_floor_never_extends() -> None:
    """安全件: 无论多温和, 系数上限恒为 1.0."""
    assert adjustment_factor(0.5, 1.0, 0.5, safety_floor=True) == pytest.approx(1.0)
    assert adjustment_factor(0.5, 0.1, 0.5, safety_floor=True) < 1.0
    assert adjustment_factor(0.5, 0.5, 0.5, (0.7, 0.9), safety_floor=True) == 0.9


@pytest.mark.parametrize("clamp", [(1.1, 1.3), (0.8, 0.7), (0, 1), (0.7, float("nan"))])
def test_invalid_safety_interval(clamp) -> None:
    with pytest.raises(ValueError):
        adjustment_factor(0.5, 0.5, 0.5, clamp, safety_floor=True)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_service_state_cannot_generate_a_due_decision(value) -> None:
    schedule = ModuleSchedule("demo", 1000, 10)
    with pytest.raises(ValueError):
        recommend(schedule, 0.5, POLICY, value, 1)
    with pytest.raises(ValueError):
        recommend(schedule, 0.5, POLICY, 1000, value)
    with pytest.raises(ValueError):
        recommend(ModuleSchedule("demo", value, 10), 0.5, POLICY, 0, 1)
    with pytest.raises(ValueError):
        adjustment_factor(value, 0.5, 0.5)
    with pytest.raises(ValueError):
        adjustment_factor(0.5, 0.5, value)


def test_invalid_score_raises() -> None:
    with pytest.raises(ValueError):
        adjustment_factor(0.5, 1.5, 0.5)
    with pytest.raises(ValueError):
        adjustment_factor(0.5, -0.1, 0.5)


def test_due_by_km() -> None:
    sched = ModuleSchedule("engine_oil", 10000, 12)
    rec = recommend(sched, 0.5, POLICY, km_since_service=10000, months_since_service=0)
    assert rec.due and rec.due_reason == "km"


def test_due_by_months() -> None:
    sched = ModuleSchedule("engine_oil", 10000, 12)
    rec = recommend(sched, 0.5, POLICY, km_since_service=0, months_since_service=12)
    assert rec.due and rec.due_reason == "months"


def test_not_due() -> None:
    sched = ModuleSchedule("engine_oil", 10000, 12)
    rec = recommend(sched, 0.5, POLICY, km_since_service=1000, months_since_service=1)
    assert not rec.due and rec.due_reason == ""


def test_gentle_driver_extends_recommendation() -> None:
    sched = ModuleSchedule("engine_oil", 10000, 12, beta=0.5)
    gentle = recommend(sched, 0.9, POLICY, 0, 0)
    aggressive = recommend(sched, 0.1, POLICY, 0, 0)
    assert gentle.adjusted_interval_km > aggressive.adjusted_interval_km
    assert gentle.adjusted_interval_km <= 13000  # 上限 1.3× 基准
    assert aggressive.adjusted_interval_km >= 7000  # 下限 0.7× 基准


def test_returned_interval_is_the_inclusive_decision_boundary() -> None:
    schedule = ModuleSchedule("demo", 10000, 12, beta=0.6)
    early = recommend(schedule, 0.2, POLICY, 0, 9.8)
    assert early.adjusted_interval_months == pytest.approx(9.84)
    assert not early.due
    at_limit = recommend(schedule, 0.2, POLICY, 0, early.adjusted_interval_months)
    assert at_limit.due and at_limit.due_reason == "months"


@pytest.mark.parametrize("scores", [[], [0.5, 0.5]])
def test_empty_or_ambiguous_demo_table_rejected(scores) -> None:
    with pytest.raises(ValueError):
        build_recommendation_table((ModuleSchedule("demo", 10000, 12),), scores, POLICY)
