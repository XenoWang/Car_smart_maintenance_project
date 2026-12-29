"""数据预处理的单元测试."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.data.preprocessing import (
    binarize_target,
    build_model_matrix,
    clip_outliers_iqr,
    drop_high_missing,
    prepare_binary_dataset,
)


def test_binarize_target_text(vehicle_df: pd.DataFrame) -> None:
    df = vehicle_df.copy()
    df["Need_Maintenance"] = np.where(df["Need_Maintenance"] == 1, "pos", "neg")
    y = binarize_target(df["Need_Maintenance"])
    pd.testing.assert_series_equal(y, vehicle_df["Need_Maintenance"])


@pytest.mark.parametrize("values", [["neg", "unknown"], ["pos", None], [0, 1.1], [1, np.nan]])
def test_invalid_labels_are_not_negative_examples(values) -> None:
    with pytest.raises(ValueError):
        binarize_target(pd.Series(values))


def test_numeric_matrix_preserves_empty_columns_and_row_identity() -> None:
    data = pd.DataFrame({"absent": [np.nan] * 3, "v": [2.0, np.nan, 5.0]}, index=[5, 1, 7])
    matrix = build_model_matrix(data, ["absent", "v"], [])
    expected = pd.DataFrame({"absent": [0.0] * 3, "v": [2.0, 3.5, 5.0]}, index=[5, 1, 7])
    pd.testing.assert_frame_equal(matrix, expected)


def test_invalid_preprocessing_controls_cannot_silently_change_features() -> None:
    data = pd.DataFrame({"signal": [1, 2, 3, 4]})
    for bad in (True, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="缺失率"):
            drop_high_missing(data, bad)
        with pytest.raises(ValueError, match="四分位距"):
            clip_outliers_iqr(data, k=bad)
    with pytest.raises(ValueError, match="重复"):
        build_model_matrix(data, ["signal"], ["signal"])
    with pytest.raises(ValueError, match="重复"):
        build_model_matrix(data, ["signal", "signal"], [])


def test_drop_high_missing() -> None:
    df = pd.DataFrame({"a": [1, np.nan, np.nan], "b": [1, 2, 3]})
    out = drop_high_missing(df, threshold=0.5)
    assert "a" not in out.columns and "b" in out.columns


def test_iqr_clip_uses_quartiles_and_does_not_modify_source() -> None:
    # 四分位数为 1 和 3。取 1.5 倍四分位距，边界为 -2 和 6。
    data = pd.DataFrame({"value": [-50.0, 1.0, 2.0, 3.0, 100.0]})
    clipped = clip_outliers_iqr(data, k=1.5)
    assert clipped["value"].tolist() == [-2.0, 1.0, 2.0, 3.0, 6.0]
    assert data["value"].tolist() == [-50.0, 1.0, 2.0, 3.0, 100.0]


def test_prepare_binary_dataset(vehicle_df: pd.DataFrame) -> None:
    X, y = prepare_binary_dataset(vehicle_df, target="Need_Maintenance")
    assert X.shape[0] == len(vehicle_df)
    assert y.isin([0, 1]).all()
    assert "Need_Maintenance" not in X.columns
    assert X.isna().sum().sum() == 0  # 中位数填充后无缺失


def test_binary_matrix_cannot_silently_retain_excluded_cost() -> None:
    # 费用完全揭示目标。字符串按字符展开后会误删单字母特征 M，并留下真实费用。
    raw = pd.DataFrame(
        {"M": [2, 4, 6], "Maintenance_Cost": [0, 500, 0], "label": [0, 1, 0]},
        index=[9, 2, 5],
    )
    for invalid in ("Maintenance_Cost", "", [" Maintenance_Cost"], [None]):
        with pytest.raises(ValueError, match="drop_columns"):
            prepare_binary_dataset(raw, "label", drop_columns=invalid)
    for columns in (["Maintenance_Cost"], ("Maintenance_Cost", "optional")):
        matrix, labels = prepare_binary_dataset(raw, "label", drop_columns=columns)
        assert matrix.columns.tolist() == ["M"]
        assert matrix["M"].to_dict() == {9: 2, 2: 4, 5: 6}
        assert labels.to_dict() == {9: 0, 2: 1, 5: 0}


def test_category_boundaries_do_not_create_the_same_column() -> None:
    # 直接用下划线拼接时，a 和 a_b 两列都可能生成 a_b_c。
    raw = pd.DataFrame({"a": ["b_c", "other", "b_c"], "a_b": ["other", "c", "c"]})
    matrix = build_model_matrix(raw, [], ["a", "a_b"])
    assert matrix.columns.is_unique
    assert matrix.shape == (3, 4)
    assert matrix.sum(axis=1).tolist() == [2, 2, 2]
    assert len(matrix.drop_duplicates()) == 3
