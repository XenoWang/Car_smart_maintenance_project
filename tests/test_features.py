"""驾驶行为特征工程的单元测试."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.data.features import (
    build_driving_features,
    select_features,
    wear_index,
)


def test_feature_shapes(trip_signals: pd.DataFrame) -> None:
    feats = build_driving_features(trip_signals, dt_s=1.0)
    assert feats.shape[0] == 2  # 两辆车
    assert "harsh_accel_per_100km" in feats.columns
    assert (feats["idle_ratio"] >= 0).all() and (feats["idle_ratio"] <= 1).all()


def test_cold_start_detected(trip_signals: pd.DataFrame) -> None:
    feats = build_driving_features(trip_signals)
    # trip2 环境温度 0°C < 5°C → 每车 1 次冷启动, 占行程数 1/2
    assert (feats["cold_start"] == 1).all()
    assert (feats["cold_start_ratio"] == 0.5).all()


def test_missing_columns_raises() -> None:
    with pytest.raises(KeyError):
        build_driving_features(pd.DataFrame({"VehId": [1]}))


def test_wear_index_bounds(trip_signals: pd.DataFrame) -> None:
    feats = build_driving_features(trip_signals)
    idx = wear_index(feats)
    assert idx.min() >= 0 and idx.max() <= 1
    assert idx.max() - idx.min() > 0  # 有区分度


def test_select_features_removes_constant_and_duplicate() -> None:
    """近零方差列与高相关冗余列应被剔除, 且仅保留其一."""
    rng = np.random.default_rng(0)
    n = 200
    x1 = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "signal": x1,
            "signal_dup": x1 + rng.normal(scale=1e-6, size=n),
            "constant": np.ones(n),
            "noise": rng.normal(size=n),
        }
    )
    y = pd.Series((x1 > 0).astype(int))
    x_tr_s, x_te_s, kept = select_features(X.iloc[:100], y.iloc[:100], X.iloc[100:])
    assert "constant" not in kept
    # 高相关对只保留一个 (与目标更相关的 signal)
    assert len({"signal", "signal_dup"} & set(kept)) == 1
    assert list(x_tr_s.columns) == kept
    assert list(x_te_s.columns) == kept
    assert len(x_te_s) == 100
