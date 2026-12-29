"""无需真实车辆数据，直接核对缺失标记和七组直方图的数学边界。"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from smart_maintenance.data.aps_features import histogram_features
from smart_maintenance.models.baseline import BaselineFeatures

GROUPS = ("ag", "ay", "az", "ba", "cn", "cs", "ee")


def histograms() -> pd.DataFrame:
    # 前两行同形、总量不同。其后依次为等分、全零、部分缺失、全缺失。
    rows = [
        [1, 3] + [0] * 8,
        [2, 6] + [0] * 8,
        [1, 1] + [0] * 8,
        [0] * 10,
        [2, np.nan] + [0] * 8,
        [np.nan] * 10,
    ]
    return pd.DataFrame(
        {f"{group}_{i:03d}": [row[i] for row in rows] for group in GROUPS for i in range(10)},
        index=[19, 2, 48, 67, 12, 84],
    )


def test_a3_does_not_drop_a_real_column_named_like_a_derived_indicator() -> None:
    data = histograms().iloc[:4].assign(missingindicator_ag_sum=[3, 7, 2, 4])
    combined = BaselineFeatures(0.5, 0, 1, add_indicator=True, histogram_groups=GROUPS)
    result = combined.fit_transform(data, np.array([1, 0, 0, 1]))
    assert result["numeric__missingindicator_ag_sum"].tolist() == [3, 7, 2, 4]
    assert "numeric__missingindicator_ag_ratio_000" not in result


def test_histogram_scales_shapes_and_missingness() -> None:
    raw = histograms()
    raw.loc[19, "ee_009"] = 4
    result = histogram_features(raw)
    assert result.index.equals(raw.index)
    assert result.shape == (6, 77)
    assert result.loc[19, "ee_sum"] == 8
    assert result.loc[19, "ee_ratio_009"] == 0.5
    assert result.loc[19, "ag_sum"] == 4
    assert result.loc[2, "ag_sum"] == 8
    for group in GROUPS:
        ratios = [f"{group}_ratio_{i:03d}" for i in range(10)]
        assert result.loc[2, ratios].tolist() == [0.25, 0.75] + [0.0] * 8
        assert result.loc[48, ratios].tolist() == [0.5, 0.5] + [0.0] * 8
        assert result.loc[67, f"{group}_sum"] == 0
        assert result.loc[67, ratios].isna().all()
    assert result.loc[[12, 84]].isna().all().all()
    assert raw.shape == (6, 70)


def test_histogram_rejects_invalid_inputs() -> None:
    raw = histograms()
    with pytest.raises(ValueError, match="ag_003"):
        histogram_features(raw.drop(columns="ag_003"))
    for value in (-1, np.inf, -np.inf):
        with pytest.raises(ValueError, match="计数"):
            histogram_features(raw.assign(cn_008=value))


def test_single_object_missing_bin_propagates_before_median_imputation() -> None:
    data = histograms()
    probe = data.loc[[19]].astype(object)
    probe.at[19, "ag_000"] = pd.NA
    result = histogram_features(probe)
    assert pd.isna(result.at[19, "ag_sum"]) and pd.isna(result.at[19, "ag_ratio_001"])
    assert result.at[19, "ay_sum"] == 4
    transformer = BaselineFeatures(0.5, 0, 1, histogram_groups=GROUPS).fit(
        data, np.array([0, 0, 1, 1, 0, 1])
    )
    # 有效整组总量为 0、2、4、8。部分缺箱应填训练中位数 3。
    assert transformer.transform(probe).at[19, "numeric__ag_sum"] == 3
    assert probe.at[19, "ag_000"] is pd.NA


@pytest.mark.parametrize("invalid", [1 + 0j, pd.Timestamp("2026-01-01"), pd.Timedelta(days=1)])
def test_bins_reject_lossy_values_before_converting_to_floats(invalid) -> None:
    probe = histograms().loc[[19]].astype(object)
    probe.at[19, "cn_002"] = invalid
    with pytest.raises(ValueError, match="实数"):
        histogram_features(probe)


def test_a1_indicator_is_fitted_only_on_retained_training_columns() -> None:
    data = pd.DataFrame(
        {
            "signal": [1.0, 3.0, np.nan, 5.0],
            "stable": [8, 5, 2, 1],
            "sparse": [np.nan, 3, np.nan, np.nan],
        },
        index=[8, 5, 21, 4],
    )
    y = np.array([0, 0, 1, 1])
    base = BaselineFeatures(0.5, 0, 1).fit(data, y)
    model = clone(BaselineFeatures(0.5, 0, 1, add_indicator=True)).fit(data, y)
    probe = pd.DataFrame({"signal": [3, np.nan], "stable": [np.nan, np.nan]}, index=[41, 20])
    # 中位数恰好等于真实观测 3，A0 无法区别。stable 在验证时才缺失，不得新建标记。
    assert base.transform(probe).to_numpy().tolist() == [[3, 3.5], [3, 3.5]]
    observed = model.transform(probe)
    assert observed.index.equals(probe.index)
    assert observed.columns.tolist() == [
        "numeric__signal",
        "numeric__stable",
        "numeric__missingindicator_signal",
    ]
    assert observed.to_numpy().tolist() == [[3, 3.5, 0], [3, 3.5, 1]]


def test_native_missing_single_object_row_preserves_order_and_rejects_lossy_values() -> None:
    train = pd.DataFrame({"left": [1, 3, 5, 7], "right": [8, 4, 9, 2]})
    model = BaselineFeatures(0.5, 0, 1, native_missing=True).fit(train, np.array([0, 0, 1, 1]))
    # 推理时一整列仅含 pd.NA，必须保留原生缺失，不填入训练中位数 4。
    probe = pd.DataFrame({"right": [12], "left": [pd.NA]}, index=[43], dtype=object)
    actual = model.transform(probe)
    assert actual.index.tolist() == [43]
    assert actual.columns.tolist() == ["numeric__left", "numeric__right"]
    np.testing.assert_array_equal(actual.to_numpy(dtype=float), [[np.nan, 12.0]])
    assert probe.at[43, "left"] is pd.NA
    for value in (pd.Timestamp("2026-01-01"), pd.Timedelta(days=1), 3 + 4j):
        bad = probe.copy()
        bad.at[43, "left"] = value
        with pytest.raises(ValueError, match="实数"):
            model.transform(bad)


def test_native_missing_restores_integer_feature_order_after_selection(tmp_path: Path) -> None:
    # 列名与位置无关，居中的常量列会被筛除。预测时保留训练顺序和真实缺失。
    train = pd.DataFrame(
        {40: [1, 3, np.nan, 5], 10: 0, 20: [4, 2, 7, 1]}, index=[7, 5, 12, 8]
    )
    model = BaselineFeatures(0.5, 0, 1, native_missing=True).fit(train, np.array([0, 0, 1, 1]))
    path = tmp_path / "native.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    assert restored.get_params()["native_missing"] is True
    probe = pd.DataFrame({99: 9, 20: [6, np.nan], 10: 0, 40: [np.nan, 8]}, index=[44, 13])
    actual = restored.transform(probe)
    assert actual.index.tolist() == [44, 13]
    np.testing.assert_array_equal(actual.to_numpy(), [[np.nan, 6], [8, np.nan]])
    with pytest.raises(ValueError, match="40"):
        restored.transform(probe.drop(columns=40))


@pytest.mark.parametrize("indicator", [False, True])
def test_legacy_feature_parameters_survive_clone_and_refit(tmp_path: Path, indicator: bool) -> None:
    train = pd.DataFrame({"sensor": [1.0, np.nan, 3.0, 5.0]})
    labels = np.array([0, 1, 0, 1])
    model = BaselineFeatures(0.5, 0, 1, add_indicator=indicator).fit(train, labels)
    # 仅在临时合成产物中模拟两代旧状态，早期版本还没有标记或分箱参数。
    del model.native_missing, model.native_missing_
    if not indicator:
        del model.add_indicator, model.histogram_groups, model.histogram_groups_
    path = tmp_path / "legacy.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    params = restored.get_params()
    assert params["native_missing"] is False and params["add_indicator"] is indicator
    assert params["histogram_groups"] == ()
    probe = pd.DataFrame({"sensor": [np.nan]})
    # 手算原始中位数为 3，重拟合后为 13，标记参数为真时缺失位始终为 1。
    assert restored.transform(probe).to_numpy().tolist() == ([[3, 1]] if indicator else [[3]])
    for transformer in (clone(restored), restored):
        transformer.fit(train + 10, labels)
        assert transformer.transform(probe).to_numpy().tolist() == (
            [[13, 1]] if indicator else [[13]]
        )


def test_a2_derives_before_imputation_and_preserves_raw_contract(tmp_path: Path) -> None:
    data = histograms()
    transformer = clone(BaselineFeatures(0.5, 0, 1, histogram_groups=GROUPS))
    transformer.fit(data, np.array([0, 0, 1, 1, 0, 1]))
    path = tmp_path / "transform.joblib"
    joblib.dump(transformer, path)
    restored = joblib.load(path)
    # 有效总量 0、2、4、8 的中位数为 3。缺箱不能先按各箱中位数补完后再求和。
    probe = data.loc[[12, 67, 19], ::-1].assign(ag_sum=999, ag_ratio_000=99)
    result = restored.transform(probe)
    assert result["numeric__ag_sum"].tolist() == [3, 0, 4]
    assert result["numeric__ag_ratio_000"].tolist() == [0.25, 0.25, 0.25]
    assert not any("missingindicator" in col for col in result)
    with pytest.raises(ValueError, match="ee_009"):
        restored.transform(probe.drop(columns="ee_009"))


def test_a3_combines_raw_indicators_and_histograms_without_derived_flags(tmp_path: Path) -> None:
    # 新的 A3 契约允许组合，保留 A2 原有零和、缺测和原始字段约束。
    data = histograms()
    combined = BaselineFeatures(0.5, 0.0, 1.0, add_indicator=True, histogram_groups=GROUPS)
    combined.fit(data, np.array([0, 0, 1, 1, 0, 1]))
    destination = tmp_path / "a3.joblib"
    joblib.dump(combined, destination)
    restored = joblib.load(destination)
    probe = data.loc[[12, 67, 19], ::-1].assign(ag_sum=999, ag_ratio_000=99)
    actual = restored.transform(probe)
    assert actual.index.tolist() == [12, 67, 19]
    assert actual["numeric__ag_sum"].tolist() == [3, 0, 4]
    assert actual["numeric__ag_ratio_000"].tolist() == [0.25, 0.25, 0.25]
    assert actual["numeric__missingindicator_ag_001"].tolist() == [1, 0, 0]
    markers = {col for col in actual if "missingindicator" in col}
    assert markers == {f"numeric__missingindicator_{name}" for name in data.columns}
    with pytest.raises(ValueError, match="ee_009"):
        restored.transform(probe.drop(columns="ee_009"))
