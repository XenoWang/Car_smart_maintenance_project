"""历史回测的单元测试."""

from __future__ import annotations

import pandas as pd
import pytest

from smart_maintenance.evaluate.backtest import run_backtest
from smart_maintenance.recommend.policy import PolicyConfig


def test_backtest_consistency(
    maintenance_history: pd.DataFrame, schedules: tuple, policy: PolicyConfig
) -> None:
    scores = pd.Series({"v0": 0.2, "v1": 0.5, "v2": 0.8})
    result = run_backtest(maintenance_history, schedules, scores, policy)
    assert result.n_vehicles == 3
    assert result.cost_base >= 0 and result.cost_policy >= 0
    d = result.to_dict()
    assert d["cost_saving"] == pytest.approx(result.cost_base - result.cost_policy)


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
                        "is_breakdown": 1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    result = run_backtest(history, schedules, scores, policy)
    assert result.n_vehicles == 3
