"""用合成数据核对共享折、成本计算、恢复和独立的官方复评入口。"""

from __future__ import annotations

import hashlib
import json
import runpy
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf, open_dict

from smart_maintenance.experiments import aps_ablation as experiment
from smart_maintenance.experiments.aps_report import paired_comparison, scores, summarize
from smart_maintenance.models.baseline import BaselineFeatures

ROOT = Path(__file__).resolve().parents[1]


def _samples(rows: int) -> pd.DataFrame:
    # 各组直方图均为常量。signal 的观测值和中位数都是 7，仅缺失状态区分类别。
    ids = np.arange(rows)
    frame = pd.DataFrame(
        {
            "class": np.where(ids % 2, "pos", "neg"),
            "stable": (ids // 2) % 2,
            "signal": np.where(ids % 2, np.nan, 7.0),
        }
    )
    for prefix in ("ag", "ay", "az", "ba", "cn", "cs", "ee"):
        for index in range(10):
            frame[f"{prefix}_{index:03d}"] = 1
    return frame


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch) -> DictConfig:
    monkeypatch.setenv("SM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    config = experiment.load_experiment_config(ROOT)
    config.model.n_estimators = 5
    config.model.n_jobs = 1
    config.ablation.output_dir = str(tmp_path / "runs")
    config.ablation.expected_features = 72
    config.ablation.expected_train_rows = 120
    config.ablation.expected_train_positives = 60
    config.ablation.expected_test_rows = 6
    config.ablation.high_missing_fraction = 0.01
    train = Path(config.data.train_path)
    assert train.is_relative_to(tmp_path)
    train.parent.mkdir(parents=True)
    _samples(120).to_csv(train, index=False, na_rep="na")
    return config


def test_reference_protocol_and_stratified_membership() -> None:
    config = experiment.load_experiment_config(ROOT)
    assert config.model.n_estimators == 300
    assert (config.seed, config.model.random_state, config.model.max_depth) == (42, 42, 12)
    assert config.model.class_weight == "balanced"
    assert (config.ablation.outer_folds, config.evaluate.oof_folds) == (5, 3)
    assert (config.ablation.min_winning_folds, config.ablation.confidence) == (4, 0.95)
    assert (config.data.cost.fp, config.data.cost.fn) == (10, 500)
    assert config.data.missing_threshold == 0.5
    assert config.features.min_variance == 1e-6
    assert config.features.corr_threshold == 0.9
    grid = config.evaluate.threshold_grid
    assert (grid.start, grid.stop, grid.count) == (0.01, 0.99, 99)
    # 只构造标签，不读真实文件或拟合模型。
    labels = pd.Series([1] * 1000 + [0] * 59000)
    plan = experiment.split_plan(labels, 5, 3, 42)
    assert plan["row_id"].tolist() == list(range(60000))
    for fold in range(1, 6):
        outer = plan["outer_fold"] == fold
        inner = plan[f"inner_{fold}"]
        assert outer.sum() == 12000 and labels[outer].sum() == 200
        assert inner.eq(0).equals(outer)
        assert inner[~outer].value_counts().to_dict() == {1: 16000, 2: 16000, 3: 16000}
        assert sorted(labels[~outer].groupby(inner[~outer]).sum()) == [266, 267, 267]


def _paired_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    # 每折基线误报 20 次，无漏报。候选全部正确，五折共少 1000 分。
    labels = np.tile([0] * 20 + [1], 5)
    base = pd.DataFrame(
        {
            "row_id": np.arange(105),
            "fold": np.repeat(np.arange(1, 6), 21),
            "label": labels,
            "prediction": 1,
        }
    )
    return base, base.assign(prediction=labels)


def test_paired_stratified_cost_and_selection_rules() -> None:
    options = OmegaConf.create(
        {"min_winning_folds": 4, "bootstrap_samples": 10000, "confidence": 0.95}
    )
    base, candidate = _paired_tables()
    result = paired_comparison(base, candidate, options, 42)
    assert result["cost_delta"] == -1000 and result["winning_folds"] == 5
    # 两个类别内各自的成本差都为常量，配对分层抽样区间应退化成单点。
    assert result["paired_cost_interval"] == [-1000, -1000]
    assert result["status"] == "eligible"
    candidate.loc[20, "prediction"] = 0
    result = paired_comparison(base, candidate, options, 42)
    assert result["cost_delta"] == -500 and result["fn_delta"] == 1
    assert result["status"] == "manual_review"

    base, candidate = _paired_tables()
    candidate.loc[candidate["fold"] > 3, "prediction"] = 1
    unstable = paired_comparison(base, candidate, options, 42)
    assert unstable["winning_folds"] == 3 and unstable["status"] == "inconclusive"
    assert paired_comparison(base, base.copy(), options, 42)["status"] == "no_improvement"
    with pytest.raises(ValueError, match="逐行一致"):
        paired_comparison(base, candidate.iloc[::-1], options, 42)


def test_four_wins_do_not_override_uncertainty() -> None:
    base, candidate = _paired_tables()
    # 前四折各少 1 次误报，最后一折多 3 次，净差只有 -10。
    base["prediction"] = base["label"]
    base.loc[[0, 21, 42, 63], "prediction"] = 1
    candidate.loc[[84, 85, 86], "prediction"] = 1
    options = OmegaConf.create(
        {"min_winning_folds": 4, "bootstrap_samples": 10000, "confidence": 0.95}
    )
    result = paired_comparison(base, candidate, options, 42)
    assert result["winning_folds"] == 4 and result["cost_delta"] == -10
    assert result["paired_cost_interval"][0] < 0 < result["paired_cost_interval"][1]
    assert result["status"] == "inconclusive"


def test_paired_changes_keep_new_and_corrected_errors_separate() -> None:
    # 同一折中一次漏报被纠正，另一次新出现。两次误报被纠正，同时新增一次。
    table = pd.DataFrame(
        {
            "row_id": range(5),
            "label": [1, 1, 0, 0, 0],
            "fold": [1] * 5,
            "prediction": [0, 1, 1, 1, 0],
        }
    )
    candidate = table.assign(prediction=[1, 0, 0, 0, 1])
    options = OmegaConf.create(
        {"min_winning_folds": 1, "bootstrap_samples": 500, "confidence": 0.95}
    )
    change = paired_comparison(table, candidate, options, 42)
    assert change["corrected_fn"] == change["introduced_fn"] == 1
    assert change["corrected_fp"] == 2 and change["introduced_fp"] == 1
    assert change["fn_delta"] == 0 and change["cost_delta"] == -10


def test_missing_strata_use_class_denominators() -> None:
    table = pd.DataFrame(
        {
            "label": [1, 1, 0, 0, 0, 1],
            "prediction": [0, 1, 0, 0, 1, 1],
            "probability": [0.1, 0.8, 0.2, 0.1, 0.7, 0.8],
            "missing_fraction": [0.1] * 5 + [0.0],
        }
    )
    result = scores(table, 0.1)
    assert result["high_missing_rates"] == {
        "positive": 2,
        "negative": 3,
        "fn_rate": 0.5,
        "fp_rate": 1 / 3,
    }
    assert result["low_missing_rates"]["fp_rate"] is None
    assert result["low_missing_rates"]["fn_rate"] == 0
    assert scores(table, 0.8)["high_missing_rates"]["fn_rate"] is None


def test_metrics_include_both_error_types_and_normalize_by_rows() -> None:
    table = pd.DataFrame(
        {
            "label": [0, 0, 1, 1],
            "prediction": [1, 0, 1, 0],
            "probability": [0.6, 0.1, 0.9, 0.4],
            "missing_fraction": [0.1, 0, 0.4, 0],
        }
    )
    result = scores(table, 0.1)
    assert result["high_missing"] == {"rows": 2, "fp": 1, "fn": 0, "cost": 10}
    assert result["low_missing"] == {"rows": 2, "fp": 0, "fn": 1, "cost": 500}
    assert result["cost_per_10000"] == 1275000
    assert result["precision"] == result["recall"] == 0.5
    assert result["roc_auc"] == 0.75
    assert result["average_precision"] == pytest.approx((1 + 2 / 3) / 2)


def test_development_rejects_wrong_data_and_cost_before_fitting(cfg: DictConfig) -> None:
    cfg.data.cost.fn = 1
    with pytest.raises(ValueError, match="500"):
        experiment.compare(cfg)
    cfg.data.cost.fn = 500
    cfg.data.train_path = cfg.data.test_path
    with pytest.raises(ValueError, match="官方测试"):
        experiment.compare(cfg)
    assert not Path(cfg.ablation.output_dir).exists()


def test_raw_feature_with_indicator_prefix_cannot_promote_a1() -> None:
    # 这列完全观测，名字像标记也不能被认作额外收益来源。
    data = pd.DataFrame({"missingindicator_speed": [0, 1, 0, 1]})
    features = BaselineFeatures(0.5, 0, 1, add_indicator=True)
    features.fit(data, pd.Series([0, 1, 0, 1]))
    record = experiment._feature_record(features)
    assert record["selected"] == ["numeric__missingindicator_speed"]
    assert record["generated"] == [] and record["selected_added"] == []


def test_preflight_rejects_invalid_workload_and_histogram_collision(cfg: DictConfig) -> None:
    cfg.model.n_estimators = 0
    with pytest.raises(ValueError, match="树数"):
        experiment.preflight(cfg)
    cfg.model.n_estimators = 5
    frame = _samples(120).rename(columns={"stable": "ag_sum"})
    frame.to_csv(cfg.data.train_path, index=False, na_rep="na")
    with pytest.raises(ValueError, match="重名"):
        experiment.preflight(cfg)
    assert not Path(cfg.ablation.output_dir).exists()


def test_preflight_rejects_tiny_nested_partitions_and_missing_stratum(cfg: DictConfig) -> None:
    cfg.ablation.boost = True
    cfg.ablation.expected_train_rows = 8
    cfg.ablation.expected_train_positives = 4
    cfg.ablation.outer_folds = cfg.ablation.min_winning_folds = cfg.evaluate.oof_folds = 2
    _samples(8).to_csv(cfg.data.train_path, index=False, na_rep="na")
    with open_dict(cfg.ablation):
        cfg.ablation.b2 = True
        cfg.ablation.b3 = False
    # 原始数据两类各有 4 行，但内层训练仅有 2 行，无法交叉拟合三折原型。
    with pytest.raises(ValueError, match="三折"):
        experiment.preflight(cfg)
    cfg.ablation.b2 = False
    cfg.ablation.b3 = True
    with pytest.raises(ValueError, match="aa_000"):
        experiment.preflight(cfg)
    cfg.ablation.b2 = True
    with pytest.raises(ValueError, match="b3"):
        experiment.preflight(cfg)
    assert not Path(cfg.ablation.output_dir).exists()


def _check_archived_folds_before_refit(run: Path, cfg: DictConfig) -> None:
    # 模拟前一折中断和靠后的折记录内部矛盾。文件摘要同时更新，单验摘要会漏检。
    later = run / "A2/fold-05"
    marker = later / "complete.json"
    original_marker = marker.read_bytes()
    for field, reason in (
        ("inner_cost", "内层折外概率"),
        ("metrics", "外层折指标"),
        ("forest_fit_params", "森林参数"),
        ("missing_depth", "森林参数"),
        ("selected_added", "入选特征"),
        ("inner_features", "内层特征"),
        ("missing_histogram", "生成记录"),
        ("omitted_derived", "缺失率筛选"),
        ("fake_derived", "原始输入"),
        ("inner_fold", "内层折外预测"),
    ):
        target = later / ("inner_oof.csv" if field == "inner_fold" else "fold.json")
        original = target.read_bytes()
        try:
            if field == "inner_fold":
                table = pd.read_csv(target, float_precision="round_trip")
                table.loc[0, "inner_fold"] = 0  # 外层留出行不能在内层折外表中出现
                table.to_csv(target, index=False)
            else:
                record = json.loads(original)
                if field == "metrics":
                    record["metrics"]["cost"] = -1
                elif field == "forest_fit_params":
                    record["forest_fit_params"]["n_estimators"] += 1
                elif field == "missing_depth":
                    del record["forest_fit_params"]["max_depth"]
                elif field == "selected_added":
                    # A2 所有分箱均为常数，不能把从未生成的特征当作入选列。
                    record["features"]["selected_added"] = ["numeric__imaginary"]
                elif field == "inner_features":
                    record["inner_features"].pop()
                elif field == "missing_histogram":
                    record["inner_features"][0]["generated"].remove("numeric__ag_sum")
                elif field == "omitted_derived":
                    # 十个分箱始终有值，不能把原始完整的衍生列写成缺失率过滤。
                    record["features"]["retained_before_encoding"].remove("ag_ratio_000")
                elif field == "fake_derived":
                    features = record["features"]
                    features["required_raw"].remove("stable")
                    features["generated"].append("numeric__stable")
                    features["selected_added"].append("numeric__stable")
                else:
                    record["inner_cost"] = -1
                target.write_text(json.dumps(record), encoding="utf-8")
            seal = json.loads(original_marker)
            seal["files"][target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
            marker.write_text(json.dumps(seal), encoding="utf-8")
            with pytest.raises(ValueError, match=reason):
                experiment.preflight(cfg, run)
            if field == "inner_fold":
                with ExitStack() as restore:
                    for path in (run / "complete.json", run / "A0/fold-01/complete.json"):
                        saved = path.rename(path.with_suffix(".pending"))
                        restore.callback(saved.rename, path)
                    with pytest.raises(ValueError, match=reason):
                        experiment.compare(cfg, run)
        finally:
            target.write_bytes(original)
            marker.write_bytes(original_marker)


@pytest.mark.parametrize("fraction", [-0.01, 1.01, np.inf, np.nan, pd.NA])
def test_scores_cannot_lose_unassigned_rows(fraction) -> None:
    table = pd.DataFrame(
        {
            "label": [0, 1],
            "prediction": [0, 1],
            "probability": [0.2, 0.7],
            "missing_fraction": pd.Series([0.1, fraction], dtype="Float64"),
        }
    )
    with pytest.raises(ValueError, match="缺失率"):
        scores(table, 0.1)
    with pytest.raises(ValueError, match="缺失率"):
        scores(table.assign(missing_fraction=0.2), fraction)


def test_a3_common_misses_are_matched_by_row_and_both_families_are_required() -> None:
    # 每折两条正例均被前三组漏报，第三条均被检出。A3 恢复一条、仍漏一条、另漏一条。
    tables = {}
    results = {}
    for name in ("A0", "A1", "A2", "A3"):
        predictions = [1, 0, 0, 0] if name == "A3" else [0, 0, 1, 1]
        tables[name] = pd.DataFrame(
            {
                "row_id": range(8),
                "label": [1, 1, 1, 0] * 2,
                "fold": [1] * 4 + [2] * 4,
                "prediction": predictions * 2,
                "probability": predictions * 2,
                "missing_fraction": 0.0,
            }
        )
        extra = ["numeric__missingindicator_x", "numeric__ag_sum"] if name == "A3" else []
        results[name] = [
            {
                "roundtrip": True,
                "threshold": 0.5,
                "fit_seconds": 1.0,
                "peak_traced_bytes": 100,
                "model_bytes": 100,
                "features": {
                    "selected": ["numeric__x", *extra],
                    "generated": extra,
                    "selected_added": extra,
                },
                "metrics": {"cost": 1000 if name == "A3" else 1010, "average_precision": 0.5},
            }
            for _ in range(2)
        ]
    options = OmegaConf.create(
        {
            "include_a3": True,
            "expected_train_rows": 8,
            "outer_folds": 2,
            "min_winning_folds": 2,
            "bootstrap_samples": 300,
            "confidence": 0.95,
            "high_missing_fraction": 0.1,
        }
    )
    group = summarize(tables, results, options, 42)["groups"]["A3"]
    assert group["common_misses"] == {"count": 4, "recovered": 2, "remaining": 2, "new_vs_all": 2}
    assert group["selected_indicators"] == group["selected_histograms"] == [1, 1]
    for row in results["A3"]:
        row["features"]["selected_added"] = ["numeric__missingindicator_x"]
    status = summarize(tables, results, options, 42)["groups"]["A3"]["comparison"]["status"]
    assert status == "incomplete_combination"


def test_a3_protocol_full_cli_and_incompatible_resume(cfg, monkeypatch, capsys):
    entry = runpy.run_path(str(ROOT / "scripts/run_aps_experiments.py"))["main"]
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(experiment, "load_experiment_config", lambda root: cfg)
    entry(["preflight", "--include-a3"])
    check = json.loads(capsys.readouterr().out)
    assert (check["remaining_fits"], check["remaining_trees"]) == (80, 400)
    assert all(f["pending"] == ["A0", "A1", "A2", "A3"] for f in check["folds"])
    assert not Path(cfg.ablation.output_dir).exists()
    calls = []
    original = BaselineFeatures.fit

    def record_fit(self, X, y):
        calls.append((self.add_indicator, bool(self.histogram_groups), tuple(X.index)))
        return original(self, X, y)

    monkeypatch.setattr(BaselineFeatures, "fit", record_fit)
    entry(["compare", "--include-a3"])
    (run,) = Path(cfg.ablation.output_dir).iterdir()
    assert len(calls) == 80
    for markers in (False, True):
        for bins in (False, True):
            memberships = [rows for m, b, rows in calls if m == markers and b == bins]
            assert len(memberships) == 20
            assert Counter(memberships) == Counter(rows for m, b, rows in calls if not m and not b)
    group = json.loads((run / "summary.json").read_bytes())["groups"]["A3"]
    # 合成表中只有 signal 的缺失标记提供信号，各分箱都为常量。
    assert group["added_generated"] == [78] * 5
    assert group["selected_indicators"] == [1] * 5
    assert group["selected_histograms"] == [0] * 5
    assert group["comparison"]["status"] == "incomplete_combination"
    assert group["cost"] == 0
    assert "A3 − A0" in (run / "report.md").read_text(encoding="utf-8")
    assert experiment.preflight(cfg, run)["completed_variant_folds"] == 20
    assert experiment.compare(cfg, run) == run and len(calls) == 80
    with pytest.raises(ValueError, match="晋级"):
        experiment.reevaluate(cfg, run, "A3")
    cfg.ablation.include_a3 = False
    with pytest.raises(ValueError, match="身份"):
        experiment.preflight(cfg, run)
    cfg.ablation.include_a3 = "false"
    with pytest.raises(ValueError, match="布尔值"):
        experiment.preflight(cfg)
    assert not Path(cfg.data.test_path).exists()


def test_shared_nested_experiment_resume_and_official_freeze(
    cfg: DictConfig, monkeypatch, capsys
) -> None:
    train_path = Path(cfg.data.train_path)
    test_path = Path(cfg.data.test_path)
    assert test_path.parent == train_path.parent
    entry = runpy.run_path(str(ROOT / "scripts/run_aps_experiments.py"))["main"]
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(experiment, "load_experiment_config", lambda root: cfg)
    fits: list[tuple[str, frozenset[int]]] = []
    original_fit = BaselineFeatures.fit
    original_load = experiment.load_aps_table
    observed = []
    interrupted = False

    def record_fit(self, X, y):
        nonlocal interrupted
        if len(fits) == 4 and not interrupted:
            interrupted = True
            raise InterruptedError("synthetic interruption")
        name = "A1" if self.add_indicator else ("A2" if self.histogram_groups else "A0")
        fits.append((name, frozenset(X.index)))
        assert np.array_equal(y, X.index.to_numpy() % 2)
        return original_fit(self, X, y)

    def read_training_only(path):
        observed.append(Path(path))
        assert Path(path) == train_path
        return original_load(path)

    monkeypatch.setattr(BaselineFeatures, "fit", record_fit)
    monkeypatch.setattr(experiment, "load_aps_table", read_training_only)
    entry(["preflight"])
    initial = json.loads(capsys.readouterr().out)
    # 3 组 × 5 折 × (内层 3 次 + 重训 1 次)，每次 5 棵树。
    assert initial["total_fits"] == initial["remaining_fits"] == 60
    assert initial["remaining_trees"] == 300
    assert initial["train"] == {"rows": 120, "positive": 60, "negative": 60}
    assert [fold["fold"] for fold in initial["folds"]] == [1, 2, 3, 4, 5]
    for fold in initial["folds"]:
        assert fold["train"] == {"rows": 96, "positive": 48, "negative": 48}
        assert fold["validation"] == {"rows": 24, "positive": 12, "negative": 12}
        assert fold["pending"] == ["A0", "A1", "A2"]
    assert not fits and not Path(cfg.ablation.output_dir).exists()
    with pytest.raises(InterruptedError, match="synthetic interruption"):
        entry(["compare"])
    (run,) = Path(cfg.ablation.output_dir).iterdir()
    first = run / "A0/fold-01/model.joblib"
    assert first.is_file() and not (run / "complete.json").exists()
    prior = first.read_bytes()
    partial = experiment.preflight(cfg, run)
    assert partial["folds"][0]["completed"] == ["A0"]
    assert partial["remaining_fits"] == 56 and partial["remaining_trees"] == 280
    assert partial["report_verified"] is False and len(fits) == 4
    with pytest.raises(FileNotFoundError):
        experiment.reevaluate(cfg, run, "A0")

    cfg.model.n_estimators = 6
    with pytest.raises(ValueError, match="身份"):
        experiment.compare(cfg, run)
    cfg.model.n_estimators = 5
    raw = train_path.read_bytes()
    try:
        train_path.write_bytes(raw + b"\n")
        with pytest.raises(ValueError, match="身份"):
            experiment.compare(cfg, run)
    finally:
        train_path.write_bytes(raw)
    split_path = run / "splits.csv"
    saved_splits = split_path.read_bytes()
    try:
        split_path.write_bytes(saved_splits + b"\n")
        with pytest.raises(ValueError, match="划分已损坏"):
            experiment.compare(cfg, run)
    finally:
        split_path.write_bytes(saved_splits)
    assert len(fits) == 4
    entry(["compare", "--resume", str(run)])
    assert len(fits) == 60
    assert first.read_bytes() == prior
    assert set(observed) == {train_path} and not test_path.exists()

    plan = pd.read_csv(run / "splits.csv")
    expected = []
    for fold in range(1, 6):
        outer_train = plan["outer_fold"] != fold
        expected.append(frozenset(plan.loc[outer_train, "row_id"]))
        for inner in (1, 2, 3):
            include = outer_train & (plan[f"inner_{fold}"] != inner)
            expected.append(frozenset(plan.loc[include, "row_id"]))
    for name in ("A0", "A1", "A2"):
        assert Counter(rows for group, rows in fits if group == name) == Counter(expected)
        all_ids = []
        for fold in range(1, 6):
            folder = run / name / f"fold-{fold:02d}"
            outer = pd.read_csv(folder / "predictions.csv")
            inner_oof = pd.read_csv(folder / "inner_oof.csv")
            fit_info = json.loads((folder / "fold.json").read_bytes())
            assert fit_info["model_bytes"] == (folder / "model.joblib").stat().st_size
            assert fit_info["roundtrip"] and fit_info["roundtrip_rows"] == 64
            assert fit_info["forest_fit_params"]["n_estimators"] == 5
            assert fit_info["train_rows"] == 96
            assert fit_info["peak_traced_bytes"] > 0
            inner = plan[f"inner_{fold}"]
            assert outer["row_id"].tolist() == plan.loc[inner == 0, "row_id"].tolist()
            assert inner_oof["row_id"].tolist() == plan.loc[inner > 0, "row_id"].tolist()
            assert inner_oof["inner_fold"].tolist() == inner[inner > 0].tolist()
            all_ids.extend(outer["row_id"])
        assert sorted(all_ids) == list(range(120))
    summary = json.loads((run / "summary.json").read_bytes())
    assert summary["stage"] == "nested_training_only"
    groups = summary["groups"]
    # 只有缺失标记能区分每对正负样本，A0、A2 只能全部判正以避免高额漏报。
    assert groups["A0"]["fold_costs"] == [120] * 5
    assert groups["A0"]["added_generated"] == [0] * 5
    assert groups["A0"]["thresholds"] == [0.01] * 5
    assert groups["A1"]["cost"] == 0 and groups["A1"]["added_selected"] == [1] * 5
    assert groups["A1"]["added_generated"] == [1] * 5
    assert groups["A1"]["comparison"]["paired_cost_interval"] == [-600, -600]
    assert groups["A1"]["comparison"]["corrected_fp"] == 60
    assert groups["A1"]["comparison"]["introduced_fn"] == 0
    assert groups["A1"]["fold_average_precision"] == [1.0] * 5
    assert groups["A1"]["high_missing_rates"]["negative"] == 0
    assert groups["A1"]["low_missing_rates"]["positive"] == 0
    assert groups["A2"]["added_generated"] == [77] * 5
    assert groups["A2"]["added_selected"] == [0] * 5
    assert groups["A2"]["comparison"]["status"] == "no_added_features"
    assert summary["eligible"] == ["A1"] and summary["recommended"] == "A1"
    assert (run / "comparison.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    curves = (run / "precision_recall.png").read_bytes()
    assert curves.startswith(b"\x89PNG\r\n\x1a\n")
    assert "precision_recall.png" in (run / "report.md").read_text(encoding="utf-8")
    assert json.loads((run / "complete.json").read_bytes())["files"]["precision_recall.png"] == (
        hashlib.sha256(curves).hexdigest()
    )
    assert "A1" in (run / "report.md").read_text(encoding="utf-8")
    comparison_rows = [
        line.split("|")[1:-1]
        for line in (run / "report.md").read_text(encoding="utf-8").splitlines()
        if line.startswith("|") and line.split("|")[1].strip().isdigit()
    ]
    # 12 个负例全被误报的成本是 120，A1 全对，A2 与 A0 打平。
    assert [list(map(int, row)) for row in comparison_rows] == [
        [fold, 120, 0, -120, 120, 0] for fold in range(1, 6)
    ]
    verified = experiment.preflight(cfg, run)
    assert verified["report_verified"] and verified["completed_variant_folds"] == 15
    assert verified["remaining_fits"] == verified["remaining_trees"] == 0
    _check_archived_folds_before_refit(run, cfg)
    assert len(fits) == 60
    assert experiment.compare(cfg, run) == run
    with pytest.raises(ValueError, match="晋级"):
        experiment.reevaluate(cfg, run, "A2")
    assert len(fits) == 60

    # 即使已有完整报告，损坏的单折也不得静默跳过或反序列化。
    try:
        first.write_bytes(b"interrupted")
        with pytest.raises(ValueError, match="完成标记"):
            experiment.compare(cfg, run)
    finally:
        first.write_bytes(prior)

    # 此时才创建独立的六行合成复评表。翻转第一对标签产生恰好一次误报和一次漏报。
    held_out = _samples(6)
    held_out.loc[[0, 1], "class"] = ["pos", "neg"]
    held_out.to_csv(test_path, index=False, na_rep="na")

    def read_after_freeze(path):
        if Path(path) == test_path:
            (frozen,) = (run / "official").glob("*/frozen.json")
            assert set(json.loads(frozen.read_bytes())["models"]) == {"A0", "A1"}
            assert len(fits) == 68
            with pytest.raises(RuntimeError, match="锁定"), experiment.exclusive_run(run):
                pytest.fail("复评读取测试集时必须仍持有运行锁")
        return original_load(path)

    monkeypatch.setattr(experiment, "load_aps_table", read_after_freeze)
    entry(["reevaluate", "--run-dir", str(run), "--candidate", "A1"])
    (official,) = (run / "official").iterdir()
    result = json.loads((official / "official.json").read_bytes())
    assert result["public_test_previously_explored"] is True
    assert result["candidate"] == "A1" and result["aps_shared_records"] == 4
    files = json.loads((official / "complete.json").read_bytes())["files"]
    required = {"official.json", "frozen.json"} | {
        f"{group}/{filename}"
        for group in ["A0", "A1"]
        for filename in ["model.joblib", "fit.json", "inner_oof.csv", "predictions.csv"]
    }
    assert files == {
        name: hashlib.sha256((official / name).read_bytes()).hexdigest() for name in required
    }
    assert result["results"]["A0"]["cost"] == 30
    assert result["results"]["A1"]["cost"] == 510
    saved = joblib.load(official / "A1/model.joblib")
    assert saved.predict(held_out.drop(columns="class")).tolist() == [0, 1, 0, 1, 0, 1]
    assert len(fits) == 68
