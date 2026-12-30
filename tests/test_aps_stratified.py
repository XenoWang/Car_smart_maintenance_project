"""B3、B4 各层的端点分布、折内隔离、局部支持与原型复用。"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold

from smart_maintenance.experiments.aps_distance import DistanceFeatures


def _empty_bins(size: int) -> pd.DataFrame:
    columns = [
        f"{group}_{i:03d}"
        for group in ("ag", "ay", "az", "ba", "cn", "cs", "ee")
        for i in range(10)
    ]
    return pd.DataFrame(0.0, index=1000 + 3 * np.arange(size), columns=columns)


def _strata() -> tuple[pd.DataFrame, pd.Series]:
    # 0 到 100 的中位数和第 95 百分位恰为 50、95。各层各 5 个正例。
    frame = _empty_bins(101)
    frame["aa_000"] = np.arange(101, dtype=float)
    labels = pd.Series(0, index=frame.index)
    for start in (0, 51, 96):
        labels.iloc[start : start + 5] = 1
    # 低层与高层全部质量在首箱，中层在末箱。不同总量不能影响原型。
    middle = frame["aa_000"].between(51, 95)
    for group in ("ag", "ay"):
        frame.loc[~middle, f"{group}_000"] = 100.0
        frame.loc[middle, f"{group}_009"] = 1.0
    frame.loc[frame.index[0], "ay_003"] = np.nan
    frame["az_000"] = (labels == 0).astype(float)
    return frame, labels


def test_local_support_is_per_group_and_class_at_frozen_edges(tmp_path: Path) -> None:
    frame, labels = _strata()
    model = clone(DistanceFeatures(stratified=True)).fit(frame, labels)
    path = tmp_path / "b3.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    probe = frame.iloc[[23, 15, 49, 11, 5], ::-1].copy()
    probe["aa_000"] = [50.0, 50.01, 95.0, 95.01, np.nan]
    result = restored.transform(probe)
    assert result.shape == (5, 56)
    assert result.index.equals(probe.index) and result.columns.is_unique
    assert restored.get_feature_names_out().tolist() == result.columns.tolist()
    # 首箱探针到正类全局原型的末箱质量是 5/15。对称卡方为 (1/3)/(2-1/3)。
    assert result["distance__ag_pos_emd"].tolist() == pytest.approx([1 / 3] * 5)
    assert result["distance__ag_pos_chi2"].tolist() == pytest.approx([1 / 5] * 5)
    assert result["distance_local__ag_pos_emd"].tolist() == pytest.approx([0, 1, 1, 0, 1 / 3])
    assert result["distance_local__ag_pos_chi2"].tolist() == pytest.approx([0, 1, 1, 0, 1 / 5])
    # ay 低层只有 4 个有效正例，退回到 14 个有效正例的全局分布。负类仍可用局部。
    assert result["distance_local__ay_pos_emd"].tolist() == pytest.approx([5 / 14, 1, 1, 0, 5 / 14])
    # 高层没有负例，负类全局原型中 40/86 的质量在末箱。
    assert result["distance_local__ay_neg_emd"].tolist() == pytest.approx(
        [0, 1, 1, 40 / 86, 40 / 86]
    )
    # az 查询行有效，但训练正类没有有效原型，不能借用负类或以零填充距离。
    assert result["distance_local__az_pos_emd"].isna().all()
    assert result["distance_local__az_neg_emd"].eq(0).all()
    pd.testing.assert_frame_equal(
        restored.transform(probe.iloc[[1]]), result.iloc[[1]], check_exact=True
    )


def test_adaptive_blends_distributions_by_valid_group_and_class_support(tmp_path: Path) -> None:
    frame, labels = _strata()
    model = clone(DistanceFeatures(stratified=True, adaptive=True)).fit(frame, labels.to_numpy())
    path = tmp_path / "b4.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    probe = frame.iloc[[23, 15, 49, 11, 5], ::-1].copy()
    probe["aa_000"] = [50.0, 50.01, 95.0, 95.01, np.nan]
    result = restored.transform(probe)
    assert result.shape == (5, 56)
    assert result.index.equals(probe.index)
    assert restored.get_feature_names_out().tolist() == result.columns.tolist()
    # ag 各层各有五个正例。全局末箱质量 1/3，局部依次为 0、1、0。
    # 混合后末箱质量 p 给出搬运距离 p、卡方 p/(2-p)。先求距离再平均会误得 1/10。
    assert result["distance__ag_pos_emd"].tolist() == pytest.approx([1 / 3] * 5)
    assert result["distance_local__ag_pos_emd"].tolist() == pytest.approx(
        [1 / 6, 2 / 3, 2 / 3, 1 / 6, 1 / 3]
    )
    assert result["distance_local__ag_pos_chi2"].tolist() == pytest.approx(
        [1 / 11, 1 / 2, 1 / 2, 1 / 11, 1 / 5]
    )
    # ay 低层缺一个正例，只有 4 份局部质量，仍应混入 5 份全局分布。
    assert result["distance_local__ay_pos_emd"].tolist() == pytest.approx(
        [25 / 126, 19 / 28, 19 / 28, 5 / 28, 5 / 14]
    )
    # 负类低层 46 行，中层 40 行，高层为空。空层和缺失分层均只有全局质量。
    assert result["distance_local__ay_neg_emd"].tolist() == pytest.approx(
        [100 / 2193, 364 / 387, 364 / 387, 40 / 86, 40 / 86]
    )
    assert result["distance_local__az_pos_emd"].isna().all()
    assert result["distance_local__az_neg_emd"].eq(0).all()
    pd.testing.assert_frame_equal(
        restored.transform(probe.iloc[[1]]), result.iloc[[1]], check_exact=True
    )


@pytest.mark.parametrize(("adaptive", "inference_emd"), [(False, 19 / 30), (True, 181 / 280)])
def test_crossfit_excludes_peer_labels_and_peer_stratifier_from_cutpoints(
    adaptive: bool, inference_emd: float
) -> None:
    frame = _empty_bins(60)
    # 仅借助规定的随机划分放置合成样本，距离期望由首末箱的已知质量手算。
    train, held = next(KFold(3, shuffle=True, random_state=42).split(frame))
    query = frame.index[held[0]]
    labels = pd.Series(1, index=frame.index)
    labels.iloc[train[::2]] = 0
    frame["aa_000"] = 50.0
    frame.loc[frame.index[train[:20]], "aa_000"] = 0.0
    frame.loc[frame.index[train[20:]], "aa_000"] = 100.0
    frame.loc[frame.index[train[:20]], "ag_000"] = 1.0
    frame.loc[frame.index[train[20:]], "ag_009"] = 1.0
    frame.loc[frame.index[held[1:]], "ag_009"] = 1.0
    frame.loc[query, "ag_000"] = 1.0
    model = DistanceFeatures(stratified=True, adaptive=adaptive)
    out = model.fit_transform(frame, labels)
    # 参照部分正例首末各 10，训练行 50 应归低层。全量推理时低层另含 19 条末箱正例。
    assert out.at[query, "distance__ag_pos_emd"] == 0.5
    # B4 低层折内 10 个首箱正例。推理用 30 份低层分布和 5 份全局分布 (末箱 29/40)。
    if adaptive:
        assert out.at[query, "distance_local__ag_pos_emd"] == pytest.approx(1 / 6)
    else:
        assert out.at[query, "distance_local__ag_pos_emd"] == 0
    assert model.transform(frame.loc[[query]]).at[
        query, "distance_local__ag_pos_emd"
    ] == pytest.approx(inference_emd)
    flipped = labels.copy()
    flipped.iloc[held] = 1 - flipped.iloc[held]
    other = clone(model).fit_transform(frame, flipped)
    pd.testing.assert_frame_equal(out.iloc[held], other.iloc[held], check_exact=True)
    # 若用全部行算分位数，改变同折其余 19 条将使中位线从 50 降为 0，查询误入中层。
    shifted = frame.copy()
    shifted.loc[frame.index[held[1:]], "aa_000"] = 0.0
    shifted_out = clone(model).fit_transform(shifted, labels)
    pd.testing.assert_series_equal(out.loc[query], shifted_out.loc[query], check_exact=True)


@pytest.mark.parametrize(("adaptive", "tied_emd"), [(False, 5 / 14), (True, 20 / 57)])
def test_missing_strata_zero_mass_and_invalid_refit_preserve_contract(
    adaptive: bool, tied_emd: float
) -> None:
    frame, labels = _strata()
    model = DistanceFeatures(stratified=True, adaptive=adaptive).fit(frame, labels)
    probe = frame.iloc[[5, 6, 7]].copy()
    probe.loc[probe.index[0], "ag_000"] = 0
    probe.loc[probe.index[1], "ag_009"] = np.nan
    before = model.transform(probe)
    assert before["distance_local__ag_pos_emd"].isna().tolist() == [True, True, False]
    for invalid in (frame.drop(columns="aa_000"), frame.assign(aa_000=np.inf)):
        with pytest.raises(ValueError, match="aa_000"):
            model.fit(invalid, labels)
        pd.testing.assert_frame_equal(before, model.transform(probe), check_exact=True)
    with pytest.raises(ValueError, match="aa_000"):
        model.transform(probe.drop(columns="aa_000"))
    missing = clone(model).fit(frame.assign(aa_000=np.nan), labels).transform(probe)
    assert missing.at[probe.index[2], "distance_local__ag_pos_emd"] == pytest.approx(1 / 3)
    # 重复边界 0、0 不能拆散 100 条同值记录。首层含 14 个正例，其中 5 个在末箱。
    repeated = frame.assign(aa_000=0.0)
    repeated.loc[repeated.index[-1], "aa_000"] = 100.0
    tied = clone(model).fit(repeated, labels).transform(probe.assign(aa_000=0.0))
    assert tied.at[probe.index[2], "distance_local__ag_pos_emd"] == pytest.approx(tied_emd)


def test_adaptive_requires_boolean_and_stratification() -> None:
    frame, labels = _strata()
    with pytest.raises(ValueError, match="adaptive"):
        DistanceFeatures(adaptive=True).fit(frame, labels)
    with pytest.raises(ValueError, match="adaptive"):
        DistanceFeatures(stratified=True, adaptive=1).fit_transform(frame, labels)


def test_b3_global_prefix_and_legacy_b2_roundtrip(tmp_path: Path) -> None:
    frame, labels = _strata()
    old = DistanceFeatures()
    current = DistanceFeatures(stratified=True)
    base = old.fit_transform(frame, labels)
    stratified = current.fit_transform(frame, labels)
    pd.testing.assert_frame_equal(stratified.iloc[:, :28], base, check_exact=True)
    assert all(name.startswith("distance_local__") for name in stratified.columns[28:])
    # 仅对合成对象移除后加的参数和状态，模拟没有分层字段的 B2 产物。
    del old.adaptive, old.stratified, old.stratified_, old.stratum_edges_
    del old.local_prototypes_, old.local_support_
    path = tmp_path / "legacy_distance.joblib"
    joblib.dump(old, path)
    restored = joblib.load(path)
    assert clone(restored).get_params()["stratified"] is False
    assert clone(restored).get_params()["adaptive"] is False
    probe = frame.iloc[[13, 53, 0], ::-1]
    readings = restored.transform(probe.drop(columns="aa_000"))
    assert readings.shape == (3, 28)
    assert readings["distance__ag_pos_emd"].tolist() == pytest.approx([1 / 3, 2 / 3, 1 / 3])
    pd.testing.assert_frame_equal(readings, current.transform(probe).iloc[:, :28], check_exact=True)
    # 早期 B3 模型没有自适应参数，恢复时保留四条有效正例不足以启用局部的原规则。
    del current.adaptive
    path = tmp_path / "legacy_stratified.joblib"
    joblib.dump(current, path)
    legacy = joblib.load(path)
    assert clone(legacy).get_params()["adaptive"] is False
    assert legacy.transform(probe).iloc[0]["distance_local__ay_pos_emd"] == pytest.approx(5 / 14)
