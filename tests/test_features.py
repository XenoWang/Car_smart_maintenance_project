"""驾驶行为特征工程的单元测试."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.data.features import (
    build_driving_features,
    select_features,
    wear_index,
)
from smart_maintenance.data.loaders import load_ved_dynamic, ved_trip_samples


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


def test_duplicate_rpm_cannot_shift_load_into_temperature(trip_signals: pd.DataFrame) -> None:
    # 第二列转速即使和第一列相同，也会让按位置取值的负荷、环境温度发生错位。
    duplicate = pd.concat([trip_signals, trip_signals[["rpm"]]], axis=1)
    with pytest.raises(ValueError, match="重名"):
        build_driving_features(duplicate)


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


def test_dropped_correlated_column_cannot_eliminate_an_independent_feature() -> None:
    # 两列正交，中间列与两端的相关系数均为 1/sqrt(2)。标签只取决于第一列。
    data = pd.DataFrame(
        {"first": [-1, -1, 1, 1], "bridge": [-2, 0, 0, 2], "last": [-1, 1, -1, 1]}
    )
    train, test, kept = select_features(data, pd.Series([0, 0, 1, 1]), data.iloc[:1], 0.7)
    assert kept == ["first", "last"]
    pd.testing.assert_frame_equal(train, data[["first", "last"]])
    assert test.iloc[0].tolist() == [-1, -1]


@pytest.mark.parametrize("temperature", ["OAT[DegC]", "Outside Air Temperature[DegC]"])
def test_ved_milliseconds_and_contiguous_events(tmp_path: Path, temperature: str) -> None:
    # 一秒内升速、匀速、降速各一段。速度时间图面积为 1.2 (km/h)·s。
    raw = pd.DataFrame(
        {
            "VehId": 9,
            "Trip": 17,
            "Timestamp(ms)": [0, 200, 400, 600, 800, 1000],
            "Vehicle Speed[km/h]": [0, 1, 2, 2, 1, 0],
            "Engine RPM[RPM]": 800,
            "Absolute Load[%]": 25,
            temperature: 3,
        }
    )
    raw.iloc[::-1].to_csv(tmp_path / "VED_171101_week.csv", index=False)
    trips = ved_trip_samples(load_ved_dynamic(tmp_path))
    vehicle = build_driving_features(trips).loc[9]
    assert vehicle["cold_start"] == 1
    assert vehicle["distance_km"] == pytest.approx(1.2 / 3600)
    assert vehicle["harsh_accel_count"] == 1
    assert vehicle["harsh_brake_count"] == 1
    assert vehicle["idle_ratio"] == pytest.approx(0.6)


def test_ratios_weight_elapsed_time_without_crossing_trip_boundaries() -> None:
    data = pd.DataFrame(
        {
            "VehId": 1,
            "Trip": [1, 1, 2, 2, 2],
            "t": [0, 60, 0, 1, 3540],
            "speed_kmh": [130, 130, 0, 0, 0],
            "rpm": 800,
            "load": 10,
            "ambient_temp": 10,
        }
    )
    vehicle = build_driving_features(data).loc[1]
    assert vehicle["speeding_ratio"] == pytest.approx(1 / 60)
    assert vehicle["idle_ratio"] == pytest.approx(59 / 60)
    assert vehicle["distance_km"] == pytest.approx(130 / 60)
    assert vehicle["harsh_brake_count"] == 0
    stationary = build_driving_features(data.iloc[2:]).loc[1]
    assert pd.isna(stationary["harsh_accel_per_100km"])
    assert pd.isna(stationary["harsh_brake_per_100km"])
    with pytest.raises(ValueError, match="时间戳"):
        build_driving_features(data.assign(t=0))
    with pytest.raises(ValueError, match="时间戳"):
        build_driving_features(data.assign(t=0), dt_s=1.0)
    with pytest.raises(ValueError, match="不等间隔"):
        build_driving_features(data, dt_s=1.0)


def test_explicit_interval_checks_timestamps_without_rescaling_distance() -> None:
    samples = pd.DataFrame(
        {
            "VehId": 1,
            "Trip": 1,
            "t": [0, 2, 4],
            "speed_kmh": 36,
            "rpm": 1000,
            "load": 5,
            "ambient_temp": 15,
        }
    )
    # 36 km/h 是 10 m/s，四秒行程恰好 40 米。
    result = build_driving_features(samples, dt_s=2).loc[1]
    assert result["distance_km"] == pytest.approx(0.04)
    assert result["speeding_ratio"] == 0 and result["idle_ratio"] == 0
    with pytest.raises(ValueError, match="时间戳"):
        build_driving_features(samples, dt_s=1)
    with pytest.raises(ValueError, match="有限正数"):
        build_driving_features(samples, dt_s=True)


def test_text_time_is_sorted_numerically() -> None:
    trips = pd.DataFrame(
        {
            "VehId": 1,
            "Trip": 2,
            "t": ["10", "2", "0"],
            "speed_kmh": [36, 36, 36],
            "rpm": 1000,
            "load": 5,
            "ambient_temp": 15,
        }
    )
    assert build_driving_features(trips).loc[1, "distance_km"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("t", [0j, 1 + 1j]),
        ("speed_kmh", pd.to_timedelta([0, 1], unit="s")),
        ("rpm", [800 + 1j, 900 + 2j]),
        ("load", pd.Series([30, pd.Timestamp("2026-01-01")], dtype=object)),
    ],
)
def test_direct_trip_features_reject_lossy_signal_casts(trip_signals, field, values) -> None:
    trips = trip_signals.iloc[:2].copy()
    trips[field] = values
    with pytest.raises(ValueError, match="实数"):
        build_driving_features(trips)


def test_object_signals_keep_missing_values_and_observed_intervals() -> None:
    raw = pd.DataFrame(
        {
            "VehId": 1,
            "Trip": 1,
            "Timestamp(ms)": ["0", "1000", "3000"],
            "Vehicle Speed[km/h]": [0, 0, 36],
            "Engine RPM[RPM]": pd.Series([800, pd.NA, 1000], dtype=object),
            "Absolute Load[%]": pd.Series([pd.NA, 30, 50], dtype=object),
            "OAT[DegC]": pd.Series([pd.NA, 2, 2], dtype=object),
        }
    )
    trips = ved_trip_samples(raw)
    assert trips["t"].tolist() == [0, 1, 3]
    vehicle = build_driving_features(trips).loc[1]
    # 只在首秒观测到区间起点转速，后两秒从静止匀加速到 10 m/s，行驶 10 米。
    assert vehicle["distance_km"] == pytest.approx(0.01)
    assert vehicle["idle_ratio"] == 1
    assert vehicle["rpm_mean"] == 900
    assert vehicle["load_mean"] == 40
    assert pd.isna(vehicle["cold_start_ratio"])


def test_missing_engine_signals_do_not_erase_other_vehicles(trip_signals: pd.DataFrame) -> None:
    trips = trip_signals.copy()
    for column in ("rpm", "load", "ambient_temp"):
        trips[column] = trips[column].astype("Float64")
        trips.loc[trips["VehId"] == 1, column] = pd.NA
    result = build_driving_features(trips)
    assert result.loc[1, "distance_km"] > 0
    unavailable = ["idle_ratio", "rpm_mean", "rpm_std", "load_mean", "cold_start_ratio"]
    assert result.loc[1, unavailable].isna().all()
    assert pd.isna(result.loc[1, "cold_start"])
    assert result.loc[2, "cold_start"] == 1
    assert result.loc[2, "load_mean"] == 40
    assert result.loc[2, "cold_start_ratio"] == 0.5
    with pytest.raises(ValueError, match="无穷"):
        build_driving_features(trips.assign(rpm=np.inf))
