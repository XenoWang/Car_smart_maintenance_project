"""提升树对照的内层预算、外层验收、训练折隔离和跨运行诊断。"""

import json
import runpy
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf
from xgboost import XGBClassifier

from smart_maintenance.experiments import aps_ablation as experiment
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
    assert set(report["outcomes"]) == {"B0_grid", "B1_grid", "B0_limited", "B1_limited"}
    for row in report["outcomes"].values():
        assert len(row["recovered_ids"]) + row["remaining"] == 1
    with pytest.raises(ValueError, match="复评"):
        experiment.reevaluate(cfg, run, "B1")
    cfg.ablation.include_a3 = True
    with pytest.raises(ValueError, match="同时"):
        experiment.preflight(cfg)
    (run / "B1/fold-01/predictions.csv").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="完成标记"):
        compare_misses(reference, run)
