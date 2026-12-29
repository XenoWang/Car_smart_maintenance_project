"""用手算分位差和搬运距离核对两种折外邻域。"""

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.experiments.aps_neighbors import neighborhood_rows

GROUPS = ("ag", "ay", "az", "ba", "cn", "cs", "ee")


def _frame(size: int) -> pd.DataFrame:
    # 初始时各组的质量都集中在首箱，原始距离应忽略这些常量列。
    return pd.DataFrame(
        {f"{g}_{i:03d}": float(i == 0) for g in GROUPS for i in range(10)},
        index=range(size),
    )


def test_percentiles_exclude_entire_query_fold_and_use_midrank() -> None:
    frame = _frame(6).assign(sensor=[15, 15, 10, 10, 20, 40])
    labels = pd.Series([1, 0, 0, 1, 0, 1])
    folds = pd.Series([1, 1, 2, 2, 3, 3])
    result = neighborhood_rows(frame, labels, folds, [1, 0])
    assert [row["row_id"] for row in result] == [1, 0]
    # 同折中有完全相同的记录。训练端分位为 1/4、1/4、5/8、7/8，查询为 1/2。
    for row in result:
        view = row["raw"]
        assert view["eligible"] == 4 and view["available"] == 1
        assert [(n["row_id"], n["distance"]) for n in view["neighbors"]] == [
            (4, 1 / 8), (2, 1 / 4), (3, 1 / 4), (5, 3 / 8)
        ]
        assert view["nearest_positive_rank"] == 3
        assert view["nearest_positive_distance"] == 1 / 4
        assert view["nearest_negative_distance"] == 1 / 8


def test_shape_distance_requires_four_shared_groups_and_normalizes_counts() -> None:
    frame = _frame(5)
    frame.loc[2] *= 9
    frame.loc[2, ["ag_000", "ag_009"]] = [0, 9]
    for g in GROUPS:
        frame.loc[3, [f"{g}_000", f"{g}_009"]] = [0, 1]
    for g in GROUPS[4:]:
        frame.loc[[2, 4], f"{g}_000"] = 0
    frame.loc[4, "ba_008"] = np.nan
    (row,) = neighborhood_rows(frame, pd.Series([1, 1, 0, 1, 1]), pd.Series([1, 1, 2, 2, 2]), [0])
    # 行 2 仅有一组搬运九格，另三组同形。行 4 仅三组有效，不能用零填充补足。
    assert [(n["row_id"], n["shared"], n["distance"]) for n in row["shape"]["neighbors"]] == [
        (2, 4, 0.25), (3, 7, 1.0)
    ]
    assert row["shape"]["nearest_positive_rank"] == 2


def test_cutoffs_ignore_labels_and_break_ties_by_row_id() -> None:
    # 折外 102 行与查询等距，跨越 20 和 100 的并列都不扩大窗口。
    frame = _frame(103).assign(sensor=[1] + [0] * 51 + [2] * 51)
    labels = pd.Series(0, index=frame.index)
    labels.loc[[20, 21, 100, 101]] = 1
    folds = pd.Series([1] + [2] * 102)
    (before,) = neighborhood_rows(frame, labels, folds, [0])
    (after,) = neighborhood_rows(frame, 1 - labels, folds, [0])
    for key, expected in (("raw", 0.25), ("shape", 0.0)):
        view = before[key]
        assert view["first_ties"] == 102
        assert view["positive_20"] == 1 and view["positive_100"] == 3
        assert view["nearest_positive_rank"] == 20
        assert after[key]["positive_20"] == 19 and after[key]["positive_100"] == 97
        for current in (view, after[key]):
            assert [(n["row_id"], n["distance"]) for n in current["neighbors"]] == [
                (i, expected) for i in range(1, 21)
            ]


def test_insufficient_coverage_is_not_an_all_negative_neighborhood() -> None:
    frame = _frame(4).assign(x=[0, 0, 1, 2], y=[np.nan, 0, 1, 2], z=[np.nan, np.nan, 1, 2])
    frame.loc[0, [f"{g}_000" for g in GROUPS[3:]]] = 0
    sparse, boundary = neighborhood_rows(frame, pd.Series([1, 1, 0, 0]), pd.Series([1, 1, 2, 2]), [0, 1])
    for key in ("raw", "shape"):
        view = sparse[key]
        assert view["eligible"] == 0 and view["neighbors"] == []
        assert view["nearest_positive_rank"] is None
        assert view["nearest_negative_distance"] is None
    # 折外仅 x、y、z 三个非常量列，至少需要两个。行 1 恰好达标。
    assert boundary["raw"]["eligible"] == 2 and boundary["raw"]["required"] == 2
    assert boundary["raw"]["nearest_positive_rank"] is None
    assert boundary["raw"]["nearest_negative_distance"] == 0.25


def test_misaligned_labels_or_folds_are_rejected() -> None:
    frame = _frame(4)
    labels = pd.Series([0, 1, 1, 0])
    folds = pd.Series([1, 1, 2, 2])
    for y, groups in ((labels.iloc[::-1], folds), (labels, folds.iloc[::-1]), (labels, folds * 0)):
        with pytest.raises(ValueError):
            neighborhood_rows(frame, y, groups, [0])
