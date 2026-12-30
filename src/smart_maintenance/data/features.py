"""驾驶行为特征工程: 从 OBD/CAN 时序信号聚合行为特征.

输入: 行程级时序 (VehId, Trip, t, speed_kmh, rpm, load, ambient_temp)
输出: 车辆级行为特征表, 作为驾驶评分模型输入.
"""

from __future__ import annotations

from math import isfinite
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from smart_maintenance.evaluate.metrics import require_real_input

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


def _event_count(mask: np.ndarray) -> int:
    """只计每个连续超阈区间的起点。"""
    return int(np.count_nonzero(np.diff(mask.astype(int), prepend=0) == 1))


def _signal_values(frame: pd.DataFrame, field: str) -> np.ndarray:
    """先拒绝有损转换，再将对象列中的缺测统一为浮点缺失。"""
    raw = require_real_input(frame, field)
    if raw.dtype.kind == "O":
        raw = np.where(pd.isna(raw), np.nan, raw)
    return raw.astype(float, copy=False)


def _trip_features(g: pd.DataFrame, dt_s: float | None) -> pd.Series:
    """相邻采样点间按平均速度积分，状态取区间起点，末点不外推。"""
    g = g.sort_values("t", kind="stable")
    speed = g["speed_kmh"].to_numpy(dtype=float)
    # 按行程转换可空信号，避免复制整张周表。整段缺测时保留空统计量。
    signals = _signal_values(g[["rpm", "load", "ambient_temp"]], "车辆信号")
    if np.isinf(signals).any():
        raise ValueError("车辆信号不能包含无穷值")
    rpm = signals[:, 0]
    rpm_series = pd.Series(rpm)
    elapsed = np.diff(g["t"].to_numpy(dtype=float))
    if (elapsed <= 0).any():
        raise ValueError("同一行程内的时间戳必须唯一")
    if dt_s is not None and elapsed.size and not np.allclose(elapsed, dt_s):
        raise ValueError("不等间隔行程或时间戳与指定的固定采样间隔不一致")
    accel = np.diff(speed) / elapsed
    speeding = speed[:-1] > SPEEDING_THRESHOLD
    idle = (speed[:-1] < IDLE_SPEED) & (rpm[:-1] > 0)
    rpm_known = np.isfinite(rpm[:-1])
    temp = signals[0, 2]
    return pd.Series(
        {
            "distance_km": float(np.dot(speed[:-1] + speed[1:], elapsed) / 7200),
            "harsh_accel_count": _event_count(accel > ACCEL_THRESHOLD),
            "harsh_brake_count": _event_count(accel < BRAKE_THRESHOLD),
            "duration_s": elapsed.sum(),
            "speeding_s": elapsed[speeding].sum(),
            "rpm_observed_s": elapsed[rpm_known].sum(),
            "idle_s": elapsed[idle & rpm_known].sum(),
            "cold_start": float(temp < COLD_START_TEMP) if pd.notna(temp) else np.nan,
            "rpm_mean": rpm_series.mean(),
            "rpm_std": rpm_series.std(),
            "load_mean": pd.Series(signals[:, 1]).mean(),
        }
    )


def build_driving_features(trips: pd.DataFrame, dt_s: float | None = None) -> pd.DataFrame:
    """行程级聚合 → 车辆级行为特征.

    Args:
        trips: 列需含 REQUIRED_COLUMNS，t 为行程内相对秒数。
        dt_s: 可用于核对等间隔数据的采样秒数。始终按时间戳的真实秒差计算。

    Returns:
        车辆级特征, 索引为 VehId, 含急加速/急减速频率(每百公里)、超速比、
        低温起步比、怠速比、转速统计等。无里程或无观测时相应比率为空。
    """
    if not trips.columns.is_unique:
        raise ValueError("VED 行程数据包含重名列")
    missing = [c for c in REQUIRED_COLUMNS if c not in trips.columns]
    if missing:
        raise KeyError(f"trips 缺少列 {missing}")
    if trips.empty or trips[["VehId", "Trip"]].isna().any().any():
        raise ValueError("行程不能为空且必须提供车辆和行程标识")
    if dt_s is not None and (
        not isinstance(dt_s, Real) or isinstance(dt_s, bool) or not isfinite(dt_s) or dt_s <= 0
    ):
        raise ValueError("固定采样间隔必须是有限正数")
    samples = _signal_values(trips[["t", "speed_kmh"]], "时间和车速")
    if not np.isfinite(samples).all() or (samples < 0).any():
        raise ValueError("时间和车速必须是非负有限数")

    # 时间必须按数值排序，不能将文本时间 10 秒排在 2 秒之前。
    grouped: Any = trips.assign(t=samples[:, 0]).groupby(
        ["VehId", "Trip"], sort=False, observed=True
    )
    trip_feats = grouped.apply(_trip_features, dt_s=dt_s, include_groups=False)
    by_vehicle = trip_feats.groupby("VehId", sort=False, observed=True)
    veh = by_vehicle.agg(
        {
            "distance_km": "sum",
            "harsh_accel_count": "sum",
            "harsh_brake_count": "sum",
            "duration_s": "sum",
            "speeding_s": "sum",
            "rpm_observed_s": "sum",
            "idle_s": "sum",
            "rpm_mean": "mean",
            "rpm_std": "mean",
            "load_mean": "mean",
        }
    )
    veh["speeding_ratio"] = veh.pop("speeding_s") / veh.pop("duration_s").replace(0, np.nan)
    veh["idle_ratio"] = veh.pop("idle_s") / veh.pop("rpm_observed_s").replace(0, np.nan)
    distance = veh["distance_km"].replace(0, np.nan)
    veh["harsh_accel_per_100km"] = veh["harsh_accel_count"] * 100 / distance
    veh["harsh_brake_per_100km"] = veh["harsh_brake_count"] * 100 / distance
    veh["cold_start"] = by_vehicle["cold_start"].sum(min_count=1)
    veh["cold_start_ratio"] = by_vehicle["cold_start"].mean()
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
    if not X_train.index.equals(y_train.index):
        raise ValueError("特征选择的标签索引必须与样本一致")
    if (
        any(isinstance(v, bool) or not isinstance(v, Real) for v in (corr_threshold, min_variance))
        or not 0 <= corr_threshold <= 1
        or not isfinite(min_variance)
        or min_variance < 0
    ):
        raise ValueError("相关阈值必须在 [0, 1] 内，方差下限必须为非负有限数")
    kept = X_train.columns[X_train.var() > min_variance].tolist()
    if not kept:
        return []
    x_tr = X_train[kept]

    # 强相关候选先选与标签相关性更高的列。并列时保持原顺序。
    corr = x_tr.corr().abs().to_numpy()
    relevance = x_tr.corrwith(y_train).abs().fillna(0.0)
    dropped = np.zeros(len(kept), dtype=bool)
    for index in np.argsort(-relevance.to_numpy(), kind="stable"):
        if not dropped[index]:
            dropped |= corr[index] > corr_threshold
            dropped[index] = False
    return [col for col, drop in zip(kept, dropped, strict=True) if not drop]
