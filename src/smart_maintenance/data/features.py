"""驾驶行为特征工程: 从 OBD/CAN 时序信号聚合行为特征.

输入: 行程级时序 (VehId, Trip, t, speed_kmh, rpm, load, ambient_temp)
输出: 车辆级行为特征表, 作为驾驶评分模型输入.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# 行为事件阈值 (领域经验值, 可按车型/场景调整)
ACCEL_THRESHOLD = 3.0  # 急加速阈值 (km/h/s)
BRAKE_THRESHOLD = -3.0  # 急减速阈值 (km/h/s)
SPEEDING_THRESHOLD = 120.0  # 超速阈值 (km/h)
COLD_START_TEMP = 5.0  # 冷启动判定环境温度 (°C)
IDLE_SPEED = 2.0  # 怠速判定车速 (km/h)
IDLE_RPM = 900.0  # 怠速判定转速 (RPM)

REQUIRED_COLUMNS = ["VehId", "Trip", "t", "speed_kmh", "rpm", "load", "ambient_temp"]

# 领域规则合成磨损指数的默认权重 (可被 wear_index(weights=...) 覆盖)
DEFAULT_WEAR_WEIGHTS = {
    "harsh_accel_per_100km": 1.0,
    "harsh_brake_per_100km": 1.2,
    "speeding_ratio": 0.5,
    "cold_start_ratio": 0.8,
    "idle_ratio": 0.3,
}


def _trip_features(g: pd.DataFrame, dt_s: float) -> pd.Series:
    """单次行程的聚合特征."""
    g = g.sort_values("t")
    accel = g["speed_kmh"].diff().div(dt_s)
    moving = g["rpm"] > 0
    return pd.Series(
        {
            "distance_km": float((g["speed_kmh"] * dt_s / 3600).sum()),
            "harsh_accel_count": int((accel > ACCEL_THRESHOLD).sum()),
            "harsh_brake_count": int((accel < BRAKE_THRESHOLD).sum()),
            "speeding_ratio": float((g["speed_kmh"] > SPEEDING_THRESHOLD).mean()),
            "cold_start": int(g["ambient_temp"].iloc[0] < COLD_START_TEMP),
            "idle_ratio": float(((g["speed_kmh"] < IDLE_SPEED) & moving).mean()),
            "rpm_mean": float(g["rpm"].mean()),
            "rpm_std": float(g["rpm"].std()),
            "load_mean": float(g["load"].mean()),
        }
    )


def build_driving_features(trips: pd.DataFrame, dt_s: float = 1.0) -> pd.DataFrame:
    """行程级聚合 → 车辆级行为特征.

    Args:
        trips: 列需含 REQUIRED_COLUMNS (t 为行程内相对秒数, dt_s 为采样间隔).
        dt_s: 采样间隔 (秒), 用于加速度与里程计算.

    Returns:
        车辆级特征, 索引为 VehId, 含急加速/急减速频率(每百公里)、超速比、
        冷启动比、怠速比、转速统计等.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in trips.columns]
    if missing:
        raise KeyError(f"trips 缺少列 {missing}")

    # pandas-stubs 未收录 include_groups 参数, 用 cast 绕过静态检查
    grouped: Any = trips.groupby(["VehId", "Trip"], sort=False)
    trip_feats = grouped.apply(_trip_features, dt_s=dt_s, include_groups=False)
    n_trips = trip_feats.groupby("VehId", sort=False).size()
    veh = trip_feats.groupby("VehId", sort=False).agg(
        {
            "distance_km": "sum",
            "harsh_accel_count": "sum",
            "harsh_brake_count": "sum",
            "speeding_ratio": "mean",
            "cold_start": "sum",
            "idle_ratio": "mean",
            "rpm_mean": "mean",
            "rpm_std": "mean",
            "load_mean": "mean",
        }
    )
    veh["harsh_accel_per_100km"] = veh["harsh_accel_count"] / (veh["distance_km"] / 100)
    veh["harsh_brake_per_100km"] = veh["harsh_brake_count"] / (veh["distance_km"] / 100)
    veh["cold_start_ratio"] = veh["cold_start"] / n_trips
    return veh


def wear_index(features: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """领域规则合成"磨损指数" (0-1, 越大磨损越严重).

    作为驾驶评分模型的回归目标; 真实项目中可用带标签数据
    (如 UAH-DriveSet 的 normal/aggressive 标签) 替换.
    """
    weights = weights or DEFAULT_WEAR_WEIGHTS
    z = pd.Series(0.0, index=features.index)
    for col, w in weights.items():
        if col not in features.columns:
            continue
        z = z + w * (features[col] - features[col].mean()) / (features[col].std() + 1e-9)
    return (z - z.min()) / (z.max() - z.min() + 1e-9)


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    corr_threshold: float = 0.9,
    min_variance: float = 1e-6,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """基于训练集的特征选择, 返回 (X_train, X_test, 保留列名).

    步骤:
      1) 移除近零方差列 (对分类几乎无信息, 常见于稀有类别 one-hot 列);
      2) 移除高相关冗余列 (|r| > corr_threshold 时保留与目标更相关的一方).

    选择依据仅来自训练集, 再同步应用到测试集, 避免数据泄漏.
    """
    final = selected_columns(X_train, y_train, corr_threshold, min_variance)
    return X_train[final], X_test[final], final


def selected_columns(
    X_train: pd.DataFrame, y_train: pd.Series, corr_threshold: float, min_variance: float
) -> list[str]:
    """只从本训练折推导保留列，供后续样本复用。"""
    kept = X_train.columns[X_train.var() > min_variance].tolist()
    x_tr = X_train[kept]

    # 仅看上三角 (含对角) 的相关系数, 避免重复比较
    corr = x_tr.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    dropped: set[str] = set()
    for col in upper.columns:
        for other in upper.index[upper[col] > corr_threshold]:
            r_col = abs(x_tr[col].corr(y_train))
            r_other = abs(x_tr[other].corr(y_train))
            dropped.add(col if r_col <= r_other else other)
    return [c for c in kept if c not in dropped]
