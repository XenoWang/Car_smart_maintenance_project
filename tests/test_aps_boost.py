"""提升树对照的内层预算、外层验收、训练折隔离和跨运行诊断。"""

import hashlib
import json
import runpy
import sys
from contextlib import ExitStack
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from xgboost import XGBClassifier

from smart_maintenance.experiments import aps_ablation as experiment
from smart_maintenance.experiments import aps_joint
from smart_maintenance.experiments.aps_budget import choose_budget_threshold
from smart_maintenance.experiments.aps_diagnostics import compare_misses
from smart_maintenance.experiments.aps_report import _limited_comparison
from smart_maintenance.models.baseline import BaselineFeatures

ROOT = Path(__file__).resolve().parents[1]


def _inner() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": [10, 22, 31, 44, 51],
            "inner_fold": [1, 2, 1, 2, 2],
            "label": [0, 0, 0, 1, 1],
            "probability": [0.5, 0.1, 0.4, 0.9, 0.2],
        }
    )


def test_budget_never_splits_ties_and_minimizes_fp_for_same_recall():
    base = _inner()
    # A2 的 0.5 恰好产生一次误报。0.6 处两负一正并列，只能整体放弃。
    tied = base.assign(probability=[0.6, 0.6, 0.2, 0.8, 0.6])
    assert choose_budget_threshold(base, tied, 0.5) == {
        "threshold": 0.8,
        "fp_budget": 1,
        "inner_fp": 0,
        "inner_fn": 1,
    }
    clean = base.assign(probability=[0.7, 0.2, 0.1, 0.8, 0.9])
    assert choose_budget_threshold(base, clean, 0.5)["threshold"] == 0.8
    # 不能因追求零误报而错过预算内可恢复的正例。
    trade = base.assign(probability=[0.7, 0.2, 0.1, 0.9, 0.4])
    assert choose_budget_threshold(base, trade, 0.5) == {
        "threshold": 0.4,
        "fp_budget": 1,
        "inner_fp": 1,
        "inner_fn": 0,
    }
    impossible = clean.assign(probability=[1.0, 0.1, 0.0, 1.0, 0.9])
    assert choose_budget_threshold(base, impossible, 1.0) == {
        "threshold": None,
        "fp_budget": 0,
        "inner_fp": None,
        "inner_fn": None,
    }
    for invalid in [
        base.iloc[::-1],
        base.assign(inner_fold=0),
        base.assign(row_id=1),
        base.assign(label=0),
        base.assign(probability=np.nan),
    ]:
        with pytest.raises(ValueError):
            choose_budget_threshold(base, invalid, 0.5)


def test_held_out_errors_cannot_reselect_inner_threshold():
    inner = _inner()
    ref_info = [{"_inner_oof": inner, "threshold": 0.5}]
    candidate_info = [{"_inner_oof": inner.assign(probability=[0.6, 0.6, 0.2, 0.8, 0.6])}]
    outer = pd.DataFrame(
        {
            "row_id": [0, 1, 2, 3],
            "label": [0, 0, 1, 1],
            "fold": 1,
            "prediction": [0, 0, 1, 1],
            "missing_fraction": 0.0,
        }
    )
    opt = OmegaConf.create(
        {
            "min_winning_folds": 1,
            "bootstrap_samples": 100,
            "confidence": 0.95,
            "high_missing_fraction": 0.1,
        }
    )
    for raw, errors, accepted in [
        ([0.8, 0.9, 0.9, 0.8], (2, 0), False),
        ([0.1, 0.2, 0.8, 0.79], (0, 1), False),
        ([0.1, 0.2, 0.8, 0.99], (0, 0), True),
    ]:
        result = _limited_comparison(
            outer, outer.assign(probability=raw), ref_info, candidate_info, opt, 42
        )
        assert result["folds"][0]["threshold"] == 0.8
        assert (result["fp"], result["fn"]) == errors
        assert result["within_limits"] is accepted


def test_cost_saving_does_not_override_the_a2_false_positive_limit():
    # 参照全判负，候选全判正。分层抽样每次净减少 490 分，误报仍超过上限。
    outer = pd.DataFrame(
        {
            "row_id": [0, 1],
            "label": [0, 1],
            "fold": 1,
            "prediction": [0, 0],
            "missing_fraction": 0.0,
            "probability": [0.9, 0.9],
        }
    )
    opt = OmegaConf.create(
        {
            "min_winning_folds": 1,
            "bootstrap_samples": 100,
            "confidence": 0.95,
            "high_missing_fraction": 0.1,
        }
    )
    ref = [{"_inner_oof": _inner(), "threshold": 0.5}]
    trial = [{"_inner_oof": _inner().assign(probability=[0.6, 0.6, 0.2, 0.8, 0.6])}]
    result = _limited_comparison(outer, outer, ref, trial, opt, 42)
    assert result["against_a2"]["paired_cost_interval"] == [-490, -490]
    assert not result["within_limits"]
    assert result["against_a2"]["status"] == "over_budget"


def test_native_missing_preserves_selected_columns_and_validation_nan():
    data = pd.DataFrame({"x": [1.0, 3.0, np.nan, 5.0], "sparse": [1.0, np.nan, np.nan, np.nan]})
    y = pd.Series([0, 1, 0, 1])
    median = BaselineFeatures(0.5, 0, 1).fit(data, y)
    native = BaselineFeatures(0.5, 0, 1, native_missing=True).fit(data, y)
    probe = pd.DataFrame({"x": [np.nan, 3.0]}, index=[9, 1])
    assert median.transform(probe)["numeric__x"].tolist() == [3.0, 3.0]
    actual = native.transform(probe)
    assert actual.columns.tolist() == ["numeric__x"]
    assert pd.isna(actual.loc[9, "numeric__x"]) and actual.loc[1, "numeric__x"] == 3
    with pytest.raises(ValueError, match="数值"):
        native.fit(data.assign(category="text"), y)


def _reject_inconsistent_archives(cfg, reference, run):
    folder = run / "B1/fold-02"
    for field, reason in (
        ("prediction", "折预测"),
        ("boost_fit_params", "参数"),
        ("threshold", "重算"),
        ("inner_fold", "内层折外"),
        ("selected", "特征选择"),
    ):
        file = {
            "prediction": folder / "predictions.csv",
            "threshold": run / "summary.json",
            "boost_fit_params": folder / "fold.json",
            "inner_fold": folder / "inner_oof.csv",
            "selected": folder / "fold.json",
        }[field]
        marker = file.parent / "complete.json"
        saved, seal = file.read_bytes(), marker.read_bytes()
        try:
            if field in {"prediction", "inner_fold"}:
                frame = pd.read_csv(file, float_precision="round_trip")
                frame.loc[0, field] = 1 - frame.loc[0, field] if field == "prediction" else 0
                frame.to_csv(file, index=False)
            else:
                data = json.loads(saved)
                if field == "threshold":
                    data["groups"]["B1"]["limited"]["folds"][0]["threshold"] = 0.0
                elif field == "selected":
                    data["features"]["selected"] = ["numeric__ag_000"]
                else:
                    data["boost_fit_params"]["n_estimators"] += 1
                file.write_text(json.dumps(data), encoding="utf-8")
            digest = json.loads(seal)
            digest["files"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
            marker.write_text(json.dumps(digest), encoding="utf-8")
            with pytest.raises(ValueError, match=reason):
                compare_misses(reference, run)
            if field == "boost_fit_params":
                with pytest.raises(ValueError, match="参数"):
                    experiment.preflight(cfg, run)
            if field == "selected":
                # 删除完成状态的效果限于临时夹具。已有折相互矛盾时，不允许补训较早的折。
                with ExitStack() as restore:
                    for path in (run / "complete.json", run / "A0/fold-01/complete.json"):
                        moved = path.rename(path.with_suffix(".pending"))
                        restore.callback(moved.rename, path)
                    with pytest.raises(ValueError, match="特征选择"):
                        experiment.preflight(cfg, run)
                    with pytest.raises(ValueError, match="特征选择"):
                        experiment.compare(cfg, run)
                    assert not (run / "A0/fold-01/complete.json").exists()
        finally:
            file.write_bytes(saved)
            marker.write_bytes(seal)


def _check_joint_review(cfg, run, data, monkeypatch):
    # 先准备隔离的四条记录，未见分箱值令该表无法被训练表覆盖。
    holdout = data.iloc[:4].copy()
    holdout["ag_009"] = 11
    holdout["signal"] = [1, 1, 0, 0]
    holdout["class"] = ["pos", "neg", "pos", "neg"]
    path = Path(cfg.data.test_path)
    assert path.parent == Path(cfg.data.train_path).parent
    holdout.to_csv(path, index=False)
    read_samples = aps_joint._read_samples
    opened = []

    def read_frozen(source, rows, width):
        (frozen_file,) = (run.parent / "joint_review").glob("*/frozen.json")
        frozen = json.loads(frozen_file.read_bytes())
        rule = frozen["rule"]
        assert frozen["thresholds"]["B1"] == max(rule["grid"], rule["budget"]["threshold"])
        assert set(frozen["thresholds"]) == {"A2", "B1"}
        assert not (frozen_file.parent / "complete.json").exists()
        for name, fingerprint in frozen["files"].items():
            assert (
                hashlib.sha256((frozen_file.parent / name).read_bytes()).hexdigest() == fingerprint
            )
        opened.append(source)
        return read_samples(source, rows, width)

    monkeypatch.setattr(aps_joint, "_read_samples", read_frozen)
    output = aps_joint.joint_review(cfg, run)
    assert opened == [path]
    assert (output / "complete.json").is_file()
    result = json.loads((output / "official.json").read_bytes())
    assert result["public_test_previously_explored"] and result["aps_shared_records"] == 0
    assert result["within_limits"] == (result["delta"]["fp"] <= 0 and result["delta"]["fn"] <= 0)
    for name in ("A2", "B1"):
        book = json.loads((output / name / "fit.json").read_bytes())
        model = joblib.load(output / name / "model.joblib")
        assert model.threshold == book["threshold"]
        prediction = model.predict(holdout.drop(columns="class")).tolist()
        if name == "B1":
            prob = model.predict_proba(holdout.drop(columns="class"))["pos"]
            assert (
                prediction
                == ((prob >= book["grid_threshold"]) & (prob >= book["budget"]["threshold"]))
                .astype(int)
                .tolist()
            )
        # 每对相同特征而标签相反，必有一个错误。
        metrics = result["results"][name]
        assert metrics["fp"] + metrics["fn"] == 2
        assert metrics["cost"] == 10 * (prediction[1] + prediction[3]) + 500 * (
            2 - prediction[0] - prediction[2]
        )


def _check_b2(entry, cfg, reference, run, monkeypatch, original, capsys):
    # 用实际 CPU 提升树检查输入维数、完整归档及跨版本回看。该合成表仅 1 个可变原始字段。
    armed = cfg.copy()
    seen = []

    def count_inputs(self, X, y, **kwargs):
        seen.append((len(X), X.shape[1]))
        if X.shape[1] == 29:
            # 所有分箱均匀，距正负类原型都应为零。
            np.testing.assert_array_equal(np.asarray(X)[:, 1:], np.zeros((len(X), 28)))
        return original(self, X, y, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(experiment, "load_experiment_config", lambda root: armed)
        scope.setattr(XGBClassifier, "fit", count_inputs)
        capsys.readouterr()
        entry(["preflight", "--b2", "--device", "cpu"])
        plan = json.loads(capsys.readouterr().out)
        assert plan["total_fits"] == 24 and plan["folds"][0]["pending"] == ["A0", "A2", "B1", "B2"]
        with pytest.raises(ValueError, match="身份"):
            experiment.preflight(armed, run)
        entry(["compare", "--b2", "--device", "cpu"])
        (current,) = [
            p for p in Path(cfg.ablation.output_dir).iterdir() if p not in (run, reference)
        ]
        assert seen == [(25, 1), (25, 1), (50, 1)] * 2 + [(25, 29), (25, 29), (50, 29)] * 2
        assert experiment.compare(armed, current) == current and len(seen) == 12
        assert experiment.preflight(armed, current)["report_verified"]
        assert not Path(cfg.data.test_path).exists()
        assert "B2 与 B1" in (current / "report.md").read_text(encoding="utf-8")
        summary = json.loads((current / "summary.json").read_bytes())
        assert summary["groups"]["B2"]["added_selected"] == [28, 28]
        assert summary["groups"]["B2"]["joint"]["against_b1"]["cost_delta"] == 0
        check = compare_misses(reference, run, b2_run=current)["b2"]
        assert check["b1_scores_reproduced"] and check["b1_decisions_changed"] == 0
        assert set(check["outcomes"]) == {
            f"{arm}_{mode}" for arm in ("B1", "B2") for mode in ("grid", "limited", "joint")
        }
        assert check["outcomes"]["B2_joint"] == check["outcomes"]["B1_joint"]
        folder = current / "B2/fold-01"
        model = joblib.load(folder / "model.joblib")
        rows = pd.read_csv(folder / "predictions.csv", float_precision="round_trip")
        probe = pd.read_csv(cfg.data.train_path).drop(columns="class").iloc[rows["row_id"]]
        assert model.predict(probe.iloc[:, ::-1]).tolist() == rows["prediction"].tolist()
        mark = folder / "complete.json"
        info = folder / "fold.json"
        meta = json.loads(info.read_bytes())
        meta["distance_features"]["crossfit_folds"] = 1
        info.write_text(json.dumps(meta), encoding="utf-8")
        digest = json.loads(mark.read_bytes())
        digest["files"]["fold.json"] = hashlib.sha256(info.read_bytes()).hexdigest()
        mark.write_text(json.dumps(digest), encoding="utf-8")
        with pytest.raises(ValueError, match="分布距离"):
            experiment.preflight(armed, current)


def test_boost_fold_weights_and_reproducible_miss_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    cfg = experiment.load_experiment_config(ROOT)
    cfg.ablation.output_dir = str(tmp_path / "runs")
    cfg.model.n_estimators = 5
    cfg.model.n_jobs = 1
    cfg.ablation.expected_train_rows = 100
    cfg.ablation.expected_train_positives = 20
    cfg.ablation.expected_features = 71
    cfg.ablation.expected_test_rows = 4
    cfg.ablation.outer_folds = cfg.ablation.min_winning_folds = 2
    cfg.evaluate.oof_folds = 2
    path = Path(cfg.data.train_path)
    assert path.is_relative_to(tmp_path)
    path.parent.mkdir(parents=True)
    # 0 号正例与所有负例不可区分。它被留出时，训练样本唯一的变动字段可完全分离其余正负例。
    positive = np.arange(100) % 5 == 0
    data = pd.DataFrame({"class": np.where(positive, "pos", "neg"), "signal": positive.astype(int)})
    data.loc[0, "signal"] = 0
    for prefix in ("ag", "ay", "az", "ba", "cn", "cs", "ee"):
        for index in range(10):
            data[f"{prefix}_{index:03d}"] = 1
    data.to_csv(path, index=False)
    cfg.ablation.include_a3 = True
    reference = experiment.compare(cfg)
    cfg.ablation.include_a3 = False
    monkeypatch.setattr(experiment, "load_experiment_config", lambda root: cfg)
    entry = runpy.run_path(str(ROOT / "scripts/run_aps_experiments.py"))["main"]
    capsys.readouterr()
    entry(["preflight", "--boost", "--device", "cpu"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["total_fits"] == 24 and plan["folds"][0]["pending"] == ["A0", "A2", "B0", "B1"]
    calls = []
    original = XGBClassifier.fit

    def record_fit(self, X, y, **kwargs):
        weights = kwargs["sample_weight"]
        assert X.index.equals(y.index)
        # 每个训练部分正例占 1/5，两类总权重相等。
        assert set(weights[y.to_numpy() == 1]) == {2.5}
        assert set(weights[y.to_numpy() == 0]) == {0.625}
        calls.append(len(y))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(XGBClassifier, "fit", record_fit)
    entry(["compare", "--boost"])
    (run,) = [p for p in (tmp_path / "runs").iterdir() if p != reference]
    assert calls == [25, 25, 50] * 4
    assert experiment.compare(cfg, run) == run and len(calls) == 12
    assert experiment.preflight(cfg, run)["report_verified"]
    assert not Path(cfg.data.test_path).exists()
    for arm in ("B0", "B1"):
        model = joblib.load(run / arm / "fold-01/model.joblib")
        rows = pd.read_csv(run / arm / "fold-01/predictions.csv", float_precision="round_trip")
        probe = data.drop(columns="class").iloc[rows.row_id]
        assert model.predict(probe).tolist() == rows.prediction.tolist()
        assert model.estimator.named_steps["features"].native_missing_ == (arm == "B1")
    capsys.readouterr()
    entry(["misses", "--reference-run", str(reference), "--boost-run", str(run)])
    report = json.loads(capsys.readouterr().out)
    assert report["common_ids"] == [0]
    profile = compare_misses(reference, run, train_path=path)
    assert profile["shape_profile"]["rows"][0]["row_id"] == 0
    assert profile["shape_profile"]["rows"][0]["valid_groups"] == 7
    assert profile["shape_profile"]["rows"][0]["emd_margin"] == 0
    assert profile["shape_profile"]["rows"][0]["chi2_margin"] == 0
    assert profile["shape_profile"]["groups"]["negatives"]["positive_both"] == 0
    assert profile["joint"]["stage"] == "retrospective_oof"
    assert profile["joint"]["recovered_ids"] == sorted(
        set(report["outcomes"]["B1_grid"]["recovered_ids"])
        & set(report["outcomes"]["B1_limited"]["recovered_ids"])
    )
    _reject_inconsistent_archives(cfg, reference, run)
    _check_b2(entry, cfg, reference, run, monkeypatch, original, capsys)
    alias = path.parent / "copy.csv"
    alias.hardlink_to(path)
    with pytest.raises(ValueError, match="官方测试"):
        compare_misses(reference, run, train_path=path, test_path=alias)
    with pytest.raises(ValueError, match="训练表"):
        compare_misses(reference, run, train_path=run / "splits.csv")
    assert set(report["outcomes"]) == {"B0_grid", "B1_grid", "B0_limited", "B1_limited"}
    for row in report["outcomes"].values():
        assert len(row["recovered_ids"]) + row["remaining"] == 1
    with pytest.raises(ValueError, match="复评"):
        experiment.reevaluate(cfg, run, "B1")
    _check_joint_review(cfg, run, data, monkeypatch)
    cfg.ablation.include_a3 = True
    with pytest.raises(ValueError, match="同时"):
        experiment.preflight(cfg)
    (run / "B1/fold-01/predictions.csv").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="完成标记"):
        compare_misses(reference, run)
