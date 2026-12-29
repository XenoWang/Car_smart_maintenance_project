"""按手算的分箱距离验证形状诊断，标签和原型只来自其他折。"""

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.experiments.aps_shapes import shape_diagnostics


def test_shape_margins_use_other_folds_and_ignore_zero_and_partial_groups():
    index = [12, 99, 61, 30, 7, 8]
    frame = pd.DataFrame(
        0.0,
        index=index,
        columns=[
            f"{group}_{i:03d}"
            for group in ("ag", "ay", "az", "ba", "cn", "cs", "ee")
            for i in range(10)
        ],
    )
    # 折 1 中负例在第一个箱，正例在最后一个箱。两者归一化搬运距离和卡方距离均为 1。
    frame.loc[12, "ag_000"] = 1
    frame.loc[99, "ag_009"] = 200
    frame.loc[61, "ag_009"] = 3
    frame.loc[30, "ag_000"] = 11
    frame.loc[7, ["ag_000", "ag_009"]] = [4, 4]
    frame.loc[8, ["ag_000", "ag_009"]] = [8, np.nan]
    y = pd.Series([0, 1, 0, 1, 0, 1], index=index)
    folds = pd.Series([1, 1, 2, 2, 2, 2], index=index)
    result = shape_diagnostics(frame, y, folds)
    assert result.index.tolist() == index
    assert result.loc[[61, 30, 7, 8], "valid_groups"].tolist() == [1, 1, 1, 0]
    for col in ("emd_margin", "chi2_margin"):
        assert result.loc[[61, 30, 7], col].tolist() == [1.0, -1.0, 0.0]
        assert pd.isna(result.at[8, col])
    flipped = y.copy()
    flipped.loc[folds == 2] = 1 - y.loc[folds == 2]
    pd.testing.assert_frame_equal(
        result.loc[folds == 2], shape_diagnostics(frame, flipped, folds).loc[folds == 2]
    )
    with pytest.raises(ValueError, match="索引"):
        shape_diagnostics(frame, y.iloc[::-1], folds)
    with pytest.raises(ValueError, match="计数"):
        shape_diagnostics(frame.assign(ag_000=-1.0), y, folds)
    # 移除正类原型的唯一有效数据，其他折不能退化为只看负类。
    frame.loc[99, "ag_009"] = 0
    assert shape_diagnostics(frame, y, folds).loc[61, "valid_groups"] == 0
