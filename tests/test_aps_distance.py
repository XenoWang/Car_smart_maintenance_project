"""B2 交叉拟合、距离尺度及训练和复评边界。"""

import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from smart_maintenance.experiments import aps_ablation
from smart_maintenance.experiments.aps_distance import DistanceFeatures
from smart_maintenance.experiments.aps_report import joint_predictions
from smart_maintenance.experiments.aps_store import training_path


def _bins():
    # 同形分布不受计数规模影响。首尾的单位质量移动九格，归一化距离恰为 1。
    frame = pd.DataFrame(
        0.0,
        index=[32, 7, 11, 64, 72, 15, 90, 3, 5],
        columns=[
            f"{group}_{i:03d}"
            for group in ("ag", "ay", "az", "ba", "cn", "cs", "ee")
            for i in range(10)
        ],
    )
    frame.loc[[32, 7, 11, 64], "ag_000"] = [1, 3, 6, 9]
    frame.loc[[72, 15, 90, 3], "ag_009"] = [1, 2, 4, 200]
    frame.loc[5, ["ag_000", "ag_009"]] = [2, 2]
    return frame, pd.Series([0] * 4 + [1] * 5, index=frame.index)


def test_distance_values_and_serialization(tmp_path):
    frame, y = _bins()
    features = clone(DistanceFeatures()).fit(frame, y)
    path = tmp_path / "distance.joblib"
    joblib.dump(features, path)
    restored = joblib.load(path)
    probe = frame.loc[[5, 32, 7, 64], ::-1].copy()
    probe.loc[7, "ag_000"] = np.nan
    probe.loc[64, "ag_000"] = 0
    out = restored.transform(probe)
    assert out.index.tolist() == [5, 32, 7, 64] and out.shape == (4, 28)
    assert out.columns.is_unique and out.loc[[7, 64]].isna().all().all()
    assert out.loc[5, "distance__ag_neg_emd"] == 0.5
    # 对 [1,0] 与 [1/2,1/2]，卡方距离为 (1/6 + 1/2) / 2。
    assert out.loc[5, "distance__ag_neg_chi2"] == pytest.approx(1 / 3)
    # 正类原型首箱为 0.1，末箱为 0.9。不能按分箱总量加权。
    assert out.loc[32, "distance__ag_pos_emd"] == pytest.approx(0.9)
    assert out.loc[32, "distance__ag_neg_chi2"] == 0
    assert out["distance__ee_pos_emd"].isna().all()
    with pytest.raises(ValueError, match="标签"):
        restored.fit(frame, y.iloc[::-1])
    with pytest.raises(ValueError, match="计数"):
        restored.fit(frame.assign(ay_000=-1), y)
    pd.testing.assert_frame_equal(out, restored.transform(probe))


def test_training_row_cannot_influence_its_own_distance():
    frame, y = _bins()
    model = DistanceFeatures(n_splits=3, random_state=42)
    training = model.fit_transform(frame, y)
    # 5 号是唯一各占一半的正例，其余正例的质量都在末箱。交叉拟合距离应为 0.5。
    assert training.at[5, "distance__ag_pos_emd"] == 0.5
    assert model.transform(frame).at[5, "distance__ag_pos_emd"] == pytest.approx(0.4)
    for index in frame.index:
        flipped = y.copy()
        flipped.at[index] = 1 - y.at[index]
        other = clone(model).fit_transform(frame, flipped)
        pd.testing.assert_series_equal(training.loc[index], other.loc[index])
    # 若某类唯一的有效样本恰好被留出，不得回退为使用该行自身。
    rare = frame.copy()
    rare.loc[[72, 15, 90, 3], "ag_009"] = 0
    result = clone(model).fit_transform(rare, y)
    assert pd.isna(result.at[5, "distance__ag_pos_emd"])
    assert result.at[5, "distance__ag_neg_emd"] == 0.5


def test_joint_threshold_uses_larger_cutoff_without_splitting_ties():
    rows = pd.DataFrame(
        {
            "fold": [1, 1, 2, 2],
            "probability": [0.6, 0.59, 0.59, 0.6],
            "threshold": [0.6, 0.6, 0.1, 0.1],
        }
    )
    rule = {"feasible": True, "folds": [{"threshold": 0.1}, {"threshold": 0.6}]}
    out = joint_predictions(rows, rule)
    assert out["prediction"].tolist() == [1, 0, 0, 1]
    assert out["threshold"].tolist() == [0.6] * 4
    with pytest.raises(ValueError, match="无可行"):
        joint_predictions(rows, {"feasible": False})


def test_official_alias_is_blocked_before_any_digest(tmp_path, monkeypatch):
    official = tmp_path / "other.csv"
    official.write_text("synthetic", encoding="utf-8")
    alias = tmp_path / "train.csv"
    alias.hardlink_to(official)
    with pytest.raises(ValueError, match="官方测试"):
        training_path(alias, official)
    assert training_path(alias, tmp_path / "missing.csv") == alias.resolve()
    cli = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/run_aps_experiments.py")
    )["main"]
    for prefix in ("--off", "--o"):
        with pytest.raises(SystemExit) as exc:
            cli(["joint-review", "--device", "cpu", "--boost-run", str(tmp_path), prefix])
        assert exc.value.code == 2
    # 构造默认的官方文件名，两个入口都应在读取摘要前识别该硬链接。
    test_path = tmp_path / "aps_failure_test_set.csv"
    test_path.hardlink_to(official)
    monkeypatch.setattr(aps_ablation, "digest_file", lambda p: pytest.fail("不能读官方文件"))
    cfg = aps_ablation.load_experiment_config(Path(__file__).resolve().parents[1])
    cfg.data.train_path = str(alias)
    cfg.data.test_path = str(test_path)
    with pytest.raises(ValueError, match="官方测试"):
        aps_ablation.preflight(cfg)
