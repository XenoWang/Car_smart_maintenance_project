"""历史回测的单元测试."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.evaluate.backtest import run_backtest
from smart_maintenance.recommend.policy import ModuleSchedule, PolicyConfig


def test_backtest_consistency(
    maintenance_history: pd.DataFrame, schedules: tuple, policy: PolicyConfig
) -> None:
    scores = pd.Series({"v0": 0.2, "v1": 0.5, "v2": 0.8})
    result = run_backtest(maintenance_history, schedules, scores, policy)
    assert result.n_vehicles == 3
    # 每车 16 个事件中有 3 次故障未到期，其余 13 次都是未到期保养。
    assert result.cost_base == result.cost_policy == 390
    assert result.to_dict()["cost_saving"] == 0


def test_missing_columns_raises(schedules: tuple, policy: PolicyConfig) -> None:
    with pytest.raises(KeyError):
        run_backtest(pd.DataFrame({"a": [1]}), schedules, pd.Series(dtype=float), policy)


def test_unknown_module_ignored(
    maintenance_history: pd.DataFrame, schedules: tuple, policy: PolicyConfig
) -> None:
    """未知模块事件不参与计费, 不影响其他模块结果."""
    scores = pd.Series({"v0": 0.2, "v1": 0.5, "v2": 0.8})
    history = pd.concat(
        [
            maintenance_history,
            pd.DataFrame(
                [
                    {
                        "vehicle_id": "v0",
                        "module": "unknown",
                        "date": pd.Timestamp("2026-06-01"),
                        "odometer": 100.0,
                        "is_breakdown": 0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    result = run_backtest(history, schedules, scores, policy)
    assert result.n_vehicles == 3
    assert result.cost_base == result.cost_policy == 390
    assert result.n_services_base == result.n_services_policy == 0
    assert result.n_breakdowns_base == result.n_breakdowns_policy == 0


def test_same_breakdown_can_change_penalty_without_disappearing(policy: PolicyConfig) -> None:
    # 首次保养两边各 7 分。随后 11000 km 处的同一次故障仅触发 10000 km 基线。
    events = pd.DataFrame(
        {
            "vehicle_id": "v",
            "module": "example",
            "date": ["2026-02-01", "2026-01-01"],
            "odometer": [11500, 500],
            "is_breakdown": [1, 0],
        }
    )
    schedules = (ModuleSchedule("example", 10000, 12, beta=0.6),)
    scores = pd.Series({"v": 1.0})
    result = run_backtest(events, schedules, scores, policy, cost_fp=7, cost_fn=80)
    assert (result.cost_base, result.cost_policy, result.cost_saving) == (87, 7, 80)
    assert (result.n_breakdowns_base, result.n_breakdowns_policy) == (1, 0)
    with pytest.raises(ValueError, match="回退"):
        run_backtest(events.assign(odometer=[400, 500]), schedules, scores, policy)
    with pytest.raises(ValueError, match="评分"):
        run_backtest(events, schedules, pd.Series(dtype=float), policy)
    for invalid in ("0.5", True, pd.NA, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"评分|score"):
            run_backtest(events, schedules, pd.Series({"v": invalid}), policy)
    with pytest.raises(ValueError, match="故障标记"):
        run_backtest(events.assign(is_breakdown=[2, 0]), schedules, scores, policy)
    with pytest.raises(ValueError, match="日期"):
        run_backtest(events.assign(date=[pd.NaT, pd.NaT]), schedules, scores, policy)


def test_odometer_accepts_numeric_text_without_coercing_time_or_complex_values(
    policy: PolicyConfig,
) -> None:
    events = pd.DataFrame(
        {
            "vehicle_id": "v",
            "module": "example",
            "date": ["2026-01-01", "2026-01-02"],
            "odometer": ["500.5", "10500.5"],
            "is_breakdown": [0, 1],
        }
    )
    schedules = (ModuleSchedule("example", 10000, 12),)
    scores = pd.Series({"v": 0.5})
    # 评分等于总体均值，首次保养罚 10，故障恰在里程边界，另罚 500。
    result = run_backtest(events, schedules, scores, policy)
    assert result.cost_base == result.cost_policy == 510
    assert result.n_breakdowns_base == result.n_breakdowns_policy == 1
    for invalid in (
        pd.date_range("2026-01-01", periods=2),
        pd.to_timedelta([500, 10500], unit="ns"),
        [500 + 2j, 10500 + 3j],
        pd.Series([500, pd.Timestamp("2026-01-02")], dtype=object),
    ):
        with pytest.raises(ValueError, match="里程表读数"):
            run_backtest(events.assign(odometer=invalid), schedules, scores, policy)


def test_half_precision_weights_preserve_one_point_at_2048(policy: PolicyConfig) -> None:
    events = pd.DataFrame(
        {
            "vehicle_id": "v",
            "module": "example",
            "date": ["2026-01-01", "2026-01-02"],
            "odometer": [0, 10000],
            "is_breakdown": [0, 1],
        }
    )
    schedules = (ModuleSchedule("example", 10000, 12),)
    # 首次提前保养罚 2048，恰好到期的故障再罚 1。半精度累计会丢掉最后一分。
    result = run_backtest(
        events,
        schedules,
        pd.Series({"v": 0.5}),
        policy,
        cost_fp=np.float16(2048),
        cost_fn=np.float16(1),
    )
    assert float(result.cost_base) == float(result.cost_policy) == 2049
    assert result.n_breakdowns_base == result.n_breakdowns_policy == 1


def test_backtest_rejects_complex_and_masked_breakdown_flags(policy: PolicyConfig) -> None:
    events = pd.DataFrame(
        {
            "vehicle_id": "v",
            "module": "example",
            "date": ["2026-01-01", "2026-02-01"],
            "odometer": [0, 10000],
            "is_breakdown": [False, True],
        }
    )
    schedules = (ModuleSchedule("example", 10000, 12),)
    scores = pd.Series({"v": 0.5})
    # 首次提前保养 10 分，恰好到期的故障 500 分。
    assert run_backtest(events, schedules, scores, policy).cost_base == 510
    for flags in ([0j, 1 + 0j], pd.Series([0, pd.NA], dtype="Int64")):
        with pytest.raises(ValueError, match="故障标记"):
            run_backtest(events.assign(is_breakdown=flags), schedules, scores, policy)


def test_duplicate_columns_and_unrepresentable_penalties_are_rejected(policy: PolicyConfig) -> None:
    events = pd.DataFrame({
        "vehicle_id": ["v", "v"], "module": "example",
        "date": ["2026-01-01", "2026-01-02"], "odometer": [1, 2], "is_breakdown": 0,
    })
    schedules = (ModuleSchedule("example", 10000, 12),)
    scores = pd.Series({"v": 0.5})
    with pytest.raises(ValueError, match="重名"):
        run_backtest(pd.concat([events, events[["date"]]], axis=1), schedules, scores, policy)
    # 两次均为提前保养，单次罚分可表示，两次相加则会溢出。
    with pytest.raises(ValueError, match="累计"):
        run_backtest(events, schedules, scores, policy, cost_fp=1e308)


def test_blank_ids_rejected_before_filtering_and_numeric_vehicles_supported(policy) -> None:
    events = pd.DataFrame(
        {
            "vehicle_id": [0, 7],
            "module": ["example", "unrelated"],
            "date": ["2026-01-01", "2026-01-02"],
            "odometer": [1000, 2000],
            "is_breakdown": [0, 0],
        }
    )
    scores = pd.Series({0: 0.5})
    schedules = (ModuleSchedule("example", 10000, 12),)
    result = run_backtest(events, schedules, scores, policy)
    # 0 是有效车号。另一辆车只有未知模块，不应需要评分或计罚分。
    assert result.n_vehicles == 1
    assert result.cost_base == result.cost_policy == 10
    for field in ("module", "vehicle_id"):
        for blank in ("", " \t"):
            invalid = events.copy()
            invalid[field] = invalid[field].astype(object)
            invalid.at[1, field] = blank
            with pytest.raises(ValueError, match="标识"):
                run_backtest(invalid, schedules, scores, policy)
    with pytest.raises(ValueError, match="模块名"):
        run_backtest(events, (ModuleSchedule(" ", 10000, 12),), scores, policy)


def test_count_only_vehicles_with_known_modules(policy: PolicyConfig) -> None:
    events = pd.DataFrame(
        {
            "vehicle_id": ["included", "unrelated"],
            "module": ["example", "unknown"],
            "date": ["2026-01-01", "2026-02-01"],
            "odometer": [1000, 2000],
            "is_breakdown": [0, 0],
        }
    )
    schedules = (ModuleSchedule("example", 10000, 12),)
    scores = pd.Series({"included": 0.5})
    result = run_backtest(events, schedules, scores, policy)
    assert result.n_vehicles == 1
    assert result.cost_base == result.cost_policy == 10
    assert run_backtest(events.iloc[1:], schedules, scores, policy).n_vehicles == 0
    with pytest.raises(ValueError, match="日期"):
        run_backtest(events.assign(date=20260101), schedules, scores, policy)
    with pytest.raises(ValueError, match="里程"):
        run_backtest(events.assign(odometer=True), schedules, scores, policy)
