"""APS 直方图分箱的逐行变换。始终先于统计填充。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from smart_maintenance.evaluate.metrics import require_real_input

HISTOGRAM_GROUPS = ("ag", "ay", "az", "ba", "cn", "cs", "ee")


def bin_names(group: str) -> list[str]:
    return [f"{group}_{index:03d}" for index in range(10)]


def derived_names(group: str) -> list[str]:
    return [f"{group}_sum", *(f"{group}_ratio_{i:03d}" for i in range(10))]


def histogram_features(
    frame: pd.DataFrame, groups: tuple[str, ...] = HISTOGRAM_GROUPS
) -> pd.DataFrame:
    """按组生成总量和十个占比。缺测不能视为零，零和时占比未定义。"""
    if not frame.columns.is_unique or len(set(groups)) != len(groups):
        raise ValueError("APS 输入字段和直方图组名必须唯一")
    features: dict[str, np.ndarray] = {}
    for group in groups:
        names = bin_names(group)
        missing = [name for name in names if name not in frame.columns]
        if missing:
            raise ValueError(f"缺少 APS 直方图字段 {missing}")
        # 混合 object 分箱须在转浮点之前处理 pd.NA，避免把缺测当零。
        raw = require_real_input(frame[names], f"直方图 {group} 计数")
        if raw.dtype.kind == "O":
            raw = np.where(pd.isna(raw), np.nan, raw)
        bins = raw.astype(np.float64, copy=False)
        if np.isinf(bins).any() or (bins < 0).any():
            raise ValueError(f"APS 直方图 {group} 存在无穷值或负计数")
        with np.errstate(over="raise"):
            total = bins.sum(axis=1)  # NaN 传播，禁止跳过缺失分箱求部分和
        ratios = np.full_like(bins, np.nan)
        np.divide(bins, total[:, None], out=ratios, where=total[:, None] > 0)
        total_name, *ratio_names = derived_names(group)
        features[total_name] = total
        for index, name in enumerate(ratio_names):
            features[name] = ratios[:, index]
    return pd.DataFrame(features, index=frame.index)
