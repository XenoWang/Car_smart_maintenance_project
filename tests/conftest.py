"""测试夹具: 全部使用合成数据, 不依赖 data/ 下的真实数据 (保证 CI 可运行)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.recommend.policy import DEFAULT_SCHEDULES, ModuleSchedule, PolicyConfig


@pytest.fixture
def policy() -> PolicyConfig:
    return PolicyConfig(clamp=(0.7, 1.3), population_mean_score=0.5)


@pytest.fixture
def schedules() -> tuple[ModuleSchedule, ...]:
    return DEFAULT_SCHEDULES


@pytest.fixture
def vehicle_df() -> pd.DataFrame:
    """合成车辆保养数据: 数值 + 类别 + 目标."""
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame(
        {
            "mileage": rng.normal(50000, 20000, n),
            "age_years": rng.integers(1, 15, n),
            "engine_size": rng.choice([1.6, 2.0, 2.5], n),
            "fuel_type": rng.choice(["petrol", "diesel", "hybrid"], n),
            "maintenance_history": rng.choice(["good", "fair", "poor"], n),
            "accidents": rng.poisson(0.5, n),
            "Need_Maintenance": rng.integers(0, 2, n),
        }
    )


@pytest.fixture
def trip_signals() -> pd.DataFrame:
    """合成 OBD 时序: 2 车 × 2 行程, 每行程 600 秒; trip2 为冷启动 (0°C).

    车辆 2 的最高车速/转速更高, 保证两车特征有区分度.
    """
    rows = []
    for veh in (1, 2):
        v_max = 60 if veh == 1 else 90
        rpm_cruise = 1500 if veh == 1 else 2200
        for trip in (1, 2):
            t = np.arange(600)
            speed = np.zeros(600)
            speed[100:200] = np.linspace(0, v_max, 100)  # 加速段
            speed[200:400] = v_max
            speed[400:500] = np.linspace(v_max, 0, 100)  # 减速段
            rpm = np.where(speed > 2, rpm_cruise, 800).astype(float)
            load = np.full(600, 40.0)
            ambient = np.full(600, 10.0 if trip == 1 else 0.0)
            rows.append(
                pd.DataFrame(
                    {
                        "VehId": veh,
                        "Trip": trip,
                        "t": t,
                        "speed_kmh": speed,
                        "rpm": rpm,
                        "load": load,
                        "ambient_temp": ambient,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def maintenance_history() -> pd.DataFrame:
    """合成保养/故障事件历史: 3 车 × 每模块 2 个事件."""
    rows = []
    for vid in ("v0", "v1", "v2"):
        for j, sched in enumerate(DEFAULT_SCHEDULES):
            for k in range(2):
                rows.append(
                    {
                        "vehicle_id": vid,
                        "module": sched.module,
                        "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=90 * (j + k)),
                        "odometer": float((j + k + 1) * 8000),
                        "is_breakdown": int((j + k) % 5 == 0),
                    }
                )
    return pd.DataFrame(rows)
