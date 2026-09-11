"""数据预处理的单元测试."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smart_maintenance.data.preprocessing import (
    binarize_target,
    drop_high_missing,
    prepare_binary_dataset,
)


def test_binarize_target_text(vehicle_df: pd.DataFrame) -> None:
    df = vehicle_df.copy()
    df["Need_Maintenance"] = np.where(df["Need_Maintenance"] == 1, "pos", "neg")
    y = binarize_target(df["Need_Maintenance"])
    assert set(y.unique()) <= {0, 1}


def test_drop_high_missing() -> None:
    df = pd.DataFrame({"a": [1, np.nan, np.nan], "b": [1, 2, 3]})
    out = drop_high_missing(df, threshold=0.5)
    assert "a" not in out.columns and "b" in out.columns


def test_prepare_binary_dataset(vehicle_df: pd.DataFrame) -> None:
    X, y = prepare_binary_dataset(vehicle_df, target="Need_Maintenance")
    assert X.shape[0] == len(vehicle_df)
    assert y.isin([0, 1]).all()
    assert "Need_Maintenance" not in X.columns
    assert X.isna().sum().sum() == 0  # 中位数填充后无缺失
