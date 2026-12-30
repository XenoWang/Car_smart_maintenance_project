"""分类基线的折内隔离、官方计分和原始样本推理回归用例。"""

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

import smart_maintenance
from smart_maintenance.config import load_config
from smart_maintenance.models.baseline import BaselineFeatures, ClassificationBaseline
from smart_maintenance.pipeline import check_aps_holdout, evaluate, read_report, run


def test_local_checkout_binding(monkeypatch, tmp_path: Path) -> None:
    # 本批在 editable 开发环境执行，解释器必须使用本次改动所在的源码。
    monkeypatch.chdir(tmp_path)
    checkout = Path(__file__).resolve().parents[1]
    assert Path(smart_maintenance.__file__).resolve().parent == checkout / "src/smart_maintenance"
    assert load_config(["data=scania_aps"]).data.cost.fn == 500


def test_transform_uses_training_median_and_vocabulary() -> None:
    train = pd.DataFrame({"v": [2, 4, 6], "group": ["a", "b", "a"]})
    features = BaselineFeatures(0.5, 0.0, 1.0).fit(train, pd.Series([0, 1, 0]))
    probe = pd.DataFrame({"group": ["unknown", "a"], "v": [np.nan, 10000]})
    result = features.transform(probe)
    assert result.iloc[0].to_dict() == {
        "numeric__v": 4,
        "category__group_a": 0,
        "category__group_b": 0,
    }
    with pytest.raises(ValueError, match="缺少分类输入字段"):
        features.transform(probe.drop(columns="v"))
    with pytest.raises(ValueError, match="重名"):
        features.transform(pd.concat([probe, probe[["v"]]], axis=1))


def test_correlated_features_align_array_labels_to_fold_rows() -> None:
    # 第一列与标签完全一致，第二列仅近似。行号模拟交叉验证切出的训练折。
    frame = pd.DataFrame(
        {"exact": [0, 0, 1, 1], "noisy": [0, 0, 0.8, 1.2]}, index=[30, 20, 90, 40]
    )
    features = BaselineFeatures(0.5, 0.0, 0.9).fit(frame, np.array([0, 0, 1, 1]))
    expected = frame[["exact"]].astype(float).rename(columns={"exact": "numeric__exact"})
    pd.testing.assert_frame_equal(features.transform(frame), expected)


def test_saved_raw_decision_uses_inclusive_threshold(tmp_path: Path) -> None:
    X = pd.DataFrame({"sensor": [1, 2, 3, 4]})
    # 正类先验固定为 1/4，森林默认多数类决策与阈值决策在此不同。
    estimator = Pipeline([("prior", DummyClassifier(strategy="prior"))]).fit(X, [0, 0, 0, 1])
    bundle = ClassificationBaseline(estimator, threshold=0.25)
    dest = tmp_path / "threshold.joblib"
    joblib.dump(bundle, dest)
    loaded = joblib.load(dest)
    for model in (bundle, loaded):
        assert model.predict_proba(X)["pos"].tolist() == [0.25] * 4
        assert model.predict(X).tolist() == [1] * 4


def test_single_inference_returns_the_decision_for_the_saved_probability(monkeypatch) -> None:
    data = pd.DataFrame({"x": [1, 2, 3, 4]}, index=[4, 7, 1, 3])
    prior = Pipeline([("prior", DummyClassifier(strategy="prior"))]).fit(data, [0, 0, 0, 1])
    bundle = ClassificationBaseline(prior, 0.25)
    original = prior.predict_proba
    calls = []

    def predict_once(frame):
        calls.append(frame.index.tolist())
        return original(frame)

    monkeypatch.setattr(prior, "predict_proba", predict_once)
    probability, decisions = bundle.predict_with_probability(data)
    assert calls == [[4, 7, 1, 3]]
    assert probability.tolist() == [0.25] * 4
    assert decisions.to_dict() == {4: 1, 7: 1, 1: 1, 3: 1}
    bundle.threshold = 0
    assert bundle.predict(data).tolist() == [1] * 4
    bundle.threshold = 1
    assert bundle.predict(data).tolist() == [0] * 4
    bundle.threshold = np.float32(0.25)
    assert bundle.predict(data).tolist() == [1] * 4
    for invalid in [float("nan"), float("inf"), -0.1, 1.1, True, "0.25", 10**400]:
        bundle.threshold = invalid
        with pytest.raises(ValueError, match="阈值"):
            bundle.predict(data)


def test_aps_folds_official_rows_and_cost(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config(["data=scania_aps", "model.n_estimators=5", "model.n_jobs=1"])
    cfg.paths.artifacts_dir = str(tmp_path)
    cfg.data.train_path = str(tmp_path / "train.csv")
    cfg.data.test_path = str(tmp_path / "official.csv")
    train = pd.DataFrame({"class": ["neg", "pos"] * 30, "sensor": [0, 100] * 30})
    official = pd.DataFrame(
        {"class": ["pos", "neg", "neg", "neg", "pos"], "sensor": [-10, 120, 150, -20, 220]}
    )
    train.to_csv(cfg.data.train_path, index=False)
    official.to_csv(cfg.data.test_path, index=False)
    seen = []
    real_fit = BaselineFeatures.fit

    def record_fit(self, X, y):
        seen.append((tuple(X.index), set(X["sensor"]), tuple(y)))
        return real_fit(self, X, y)

    monkeypatch.setattr(BaselineFeatures, "fit", record_fit)
    metrics = run(cfg)
    assert metrics == {"n_false_positives": 2, "n_false_negatives": 1, "total_cost": 520}
    for rows, values, labels in seen:
        assert values == {0, 100}
        assert labels == tuple(i % 2 for i in rows)
    assert sorted(len(rows) for rows, _, _ in seen) == [40, 40, 40, 60]
    folds = [rows for rows, _, _ in seen if len(rows) == 40]
    assert Counter(i for rows in folds for i in rows) == dict.fromkeys(range(60), 2)
    (directory,) = (tmp_path / "classification/scania_aps/baseline").iterdir()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["aps_shared_records"] == 0
    assert (manifest["train_rows"], manifest["test_rows"], manifest["split"]) == (
        60,
        5,
        "official_aps_test",
    )
    bundle = joblib.load(directory / "model.joblib")
    assert bundle.predict(official[["sensor"]]).tolist() == [0, 1, 1, 0, 1]
    evaluate(cfg)
    # 计分正确、行数合理但不属于本次运行的报告也必须拒绝。
    report = directory / "metrics.json"
    saved_report = report.read_bytes()
    assert json.loads(saved_report) == {
        "n_false_positives": 2,
        "n_false_negatives": 1,
        "total_cost": 520,
    }
    replaced = {"n_false_positives": 1, "n_false_negatives": 1, "total_cost": 510}
    try:
        report.write_text(json.dumps(replaced), encoding="utf-8")
        with pytest.raises(ValueError, match="摘要"):
            evaluate(cfg)
        report.write_text(json.dumps({**replaced, "total_cost": 511}), encoding="utf-8")
        with pytest.raises(ValueError, match="总分"):
            evaluate(cfg)
    finally:
        report.write_bytes(saved_report)


def test_non_aps_only_counts_and_preserves_old_artifacts(tmp_path: Path) -> None:
    cfg = load_config(["data=logistics", "model.n_estimators=5", "model.n_jobs=1"])
    cfg.paths.artifacts_dir = str(tmp_path)
    cfg.data.path = str(tmp_path / "snapshot.csv")
    pd.DataFrame({"signal": [0, 100] * 30, "Maintenance_Required": [0, 1] * 30}).to_csv(
        cfg.data.path, index=False
    )
    legacy = tmp_path / "model.joblib"
    legacy.write_bytes(b"historic artifact")
    for _ in range(2):
        assert run(cfg) == {"n_false_positives": 0, "n_false_negatives": 0}
    assert legacy.read_bytes() == b"historic artifact"
    snapshots = list((tmp_path / "classification/logistics/baseline").glob("*/manifest.json"))
    assert len(snapshots) == 2
    for path in snapshots:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert (manifest["train_rows"], manifest["test_rows"]) == (48, 12)
        assert manifest["cost"] is None
        assert manifest["threshold"] == 0.5
    cfg.experiment.resume = True
    with pytest.raises(ValueError, match="从零训练"):
        run(cfg)


@pytest.mark.parametrize(
    ("dataset", "reserved"),
    [("vehicle_maintenance", "Need_Maintenance"), ("logistics", "Maintenance_Required")],
)
@pytest.mark.parametrize("keep_original", [False, True])
def test_configured_target_is_never_a_predictor(
    tmp_path: Path, dataset: str, reserved: str, keep_original: bool
) -> None:
    cfg = load_config([f"data={dataset}", "model.n_estimators=5", "model.n_jobs=1"])
    cfg.paths.artifacts_dir = str(tmp_path)
    cfg.data.path = str(tmp_path / "labels.csv")
    cfg.data.target = "outcome"
    data = pd.DataFrame({"signal": [0, 100] * 30, "outcome": [0, 1] * 30})
    if keep_original:
        data[reserved] = 1 - data["outcome"]
    data.to_csv(cfg.data.path, index=False)
    assert run(cfg) == {"n_false_positives": 0, "n_false_negatives": 0}
    (run_dir,) = (tmp_path / "classification" / dataset / "baseline").iterdir()
    manifest = json.loads((run_dir / "manifest.json").read_bytes())
    assert manifest["target"] == "outcome" and manifest["required_raw_columns"] == ["signal"]
    if keep_original:
        assert reserved in manifest["excluded_columns"]
    model = joblib.load(run_dir / "model.joblib")
    assert model.predict(pd.DataFrame({"signal": [100, 0]})).tolist() == [1, 0]


@pytest.mark.parametrize(
    "bad_columns",
    ["Maintenance_Cost", "", [" Maintenance_Cost"], ["Maintenance_Cost "], [""], [42], None],
)
def test_drop_columns_invalid_configuration_precedes_input_access(
    tmp_path: Path, bad_columns
) -> None:
    cfg = load_config(["data=logistics"])
    cfg.data.drop_columns = bad_columns
    cfg.data.path = str(tmp_path / "missing.csv")
    cfg.paths.artifacts_dir = str(tmp_path / "output")
    with pytest.raises(ValueError, match="drop_columns"):
        run(cfg)
    assert not (tmp_path / "output").exists()


def test_explicit_exclusions_remove_leaking_columns_and_tolerate_absent_fields(tmp_path: Path) -> None:
    cfg = load_config(["data=logistics", "model.n_estimators=5", "model.n_jobs=1"])
    cfg.paths.artifacts_dir = str(tmp_path)
    cfg.data.path = str(tmp_path / "labels.csv")
    cfg.data.drop_columns = ["Maintenance_Cost", "optional_id"]
    # 结算费用直接编码标签，若未排除，模型将依赖预测时不可得的数据。
    pd.DataFrame(
        {
            "Maintenance_Required": [0, 1] * 30,
            "Maintenance_Cost": [0, 500] * 30,
            "mileage": [0, 100] * 30,
        }
    ).to_csv(cfg.data.path, index=False)
    assert run(cfg) == {"n_false_positives": 0, "n_false_negatives": 0}
    (directory,) = (tmp_path / "classification/logistics/baseline").iterdir()
    manifest = json.loads((directory / "manifest.json").read_bytes())
    assert manifest["required_raw_columns"] == ["mileage"]
    assert "Maintenance_Cost" in manifest["excluded_columns"]
    model = joblib.load(directory / "model.joblib")
    assert model.predict(pd.DataFrame({"mileage": [100, 0]})).tolist() == [1, 0]


def test_holdout_rejects_signed_zero_copies_without_mutating_inputs() -> None:
    train = pd.DataFrame({"class": ["neg", "pos", "neg"], "sensor": [-0.0, 0.0, 3.0]})
    test = pd.DataFrame({"sensor": [0.0, -0.0, 3.0], "class": [0, 1, 0]})
    original_train, original_test = train.copy(), test.copy()
    with pytest.raises(ValueError, match="完全相同"):
        check_aps_holdout(train, test)
    with pytest.raises(ValueError, match="全部包含"):
        check_aps_holdout(train, test.iloc[[1, 0]])
    # 只有零的符号可以忽略，最小的正浮点数仍须与零区分。
    partial = test.copy()
    partial.loc[0, "sensor"] = np.nextafter(0.0, 1.0)
    assert check_aps_holdout(train, partial) == 2
    pd.testing.assert_frame_equal(train, original_train, check_exact=True)
    pd.testing.assert_frame_equal(test, original_test, check_exact=True)
    # 常规数值相等断言无法检测正负零改写，另查原始符号位。
    assert np.signbit(train["sensor"]).tolist() == [True, False, False]
    assert np.signbit(test["sensor"]).tolist() == [False, True, False]
    assert np.signbit(partial["sensor"]).tolist() == [False, True, False]


def test_holdout_counts_multiplicity_and_aligns_label_encodings() -> None:
    train = pd.DataFrame({"class": ["neg", "pos", "neg"], "sensor": [0, 1, 2]})
    test = pd.DataFrame({"sensor": [1.0, 0.0], "class": [1, 0]})
    with pytest.raises(ValueError, match="全部包含"):
        check_aps_holdout(train, test)
    # 训练表中相同记录只有一份，多出的副本不重复计数。
    assert check_aps_holdout(train, test.iloc[[0, 0, 1]]) == 2
    assert check_aps_holdout(train, test.assign(**{"class": [0, 0]})) == 1


def test_aps_rejects_duplicate_table_and_underpopulated_folds(tmp_path: Path) -> None:
    cfg = load_config(["data=scania_aps"])
    cfg.data.train_path = str(tmp_path / "first.csv")
    cfg.data.test_path = str(tmp_path / "copy.csv")
    cfg.paths.artifacts_dir = str(tmp_path / "outputs")
    table = pd.DataFrame({"class": ["neg", "pos"] * 4, "sensor": range(8)})
    table.to_csv(cfg.data.train_path, index=False)
    table.to_csv(cfg.data.test_path, index=False)
    with pytest.raises(ValueError, match="完全相同"):
        run(cfg)
    table.iloc[[5, 2, 0, 1]].to_csv(cfg.data.test_path, index=False)
    with pytest.raises(ValueError, match="全部包含"):
        run(cfg)
    table.iloc[::-1][["sensor", "class"]].astype({"sensor": float}).to_csv(
        cfg.data.test_path, index=False
    )
    with pytest.raises(ValueError, match="完全相同"):
        run(cfg)
    cfg.data.target = "sensor"
    with pytest.raises(ValueError, match="class"):
        run(cfg)
    cfg.data.target = "class"
    table.iloc[:4].to_csv(cfg.data.train_path, index=False)
    with pytest.raises(ValueError, match="折数"):
        run(cfg)
    assert not (tmp_path / "outputs").exists()


def test_report_identity_and_incomplete_run(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config(["data=logistics"])
    cfg.paths.artifacts_dir = str(tmp_path)
    root = tmp_path / "classification/logistics/baseline"
    report = root / "run-1"
    report.mkdir(parents=True)
    (root / "run-2").mkdir()  # 模拟最新一次尚未发布指标。
    (root / "run-3").mkdir()
    (root / "run-3/metrics.json").write_text("{}", encoding="utf-8")  # 只有指标，缺运行清单。
    (report / "metrics.json").write_text('{"n_false_positives": 2, "n_false_negatives": 3}')
    identity = {
        "dataset": "logistics", "run_id": "run-1", "target": "Maintenance_Required",
        "experiment": "baseline", "split": "internal_stratified_holdout", "threshold": 0.5,
        "config": {"model": {"name": "module_weights"}},
    }
    manifest = report / "manifest.json"
    manifest.write_text(json.dumps(identity), encoding="utf-8")
    messages = []
    monkeypatch.setattr("smart_maintenance.pipeline.log.info", lambda _, **kw: messages.append(kw))
    evaluate(cfg)
    assert messages[0]["run_id"] == "run-1"
    assert messages[0]["metrics"] == {"n_false_positives": 2, "n_false_negatives": 3}
    for key in ("dataset", "run_id", "experiment", "target", "split"):
        manifest.write_text(json.dumps({**identity, key: "elsewhere"}), encoding="utf-8")
        with pytest.raises(ValueError, match="不匹配"):
            evaluate(cfg)
    for malformed in (None, {"model": None}):
        manifest.write_text(json.dumps({**identity, "config": malformed}), encoding="utf-8")
        with pytest.raises(ValueError, match="不匹配"):
            evaluate(cfg)
    # JSON 布尔值在 Python 中属于整数子类，但不属于数值阈值。
    for invalid in (None, False, True, "0.5", -0.01, 1.01):
        manifest.write_text(json.dumps({**identity, "threshold": invalid}), encoding="utf-8")
        with pytest.raises(ValueError, match="阈值"):
            evaluate(cfg)
    assert len(messages) == 1
    for endpoint in (0, 1):
        manifest.write_text(json.dumps({**identity, "threshold": endpoint}), encoding="utf-8")
        evaluate(cfg)
    assert [message["threshold"] for message in messages] == [0.5, 0, 1]
    cfg.model.name = "survival"
    with pytest.raises(ValueError, match="仅支持"):
        evaluate(cfg)


def test_real_category_named_missing_remains_distinct_after_roundtrip(tmp_path: Path) -> None:
    # 三种特殊输入分别是空值、同名文本和带转义前缀的文本。
    raw = pd.DataFrame({"kind": [None, "missing", r"\missing", "regular"]}, index=[2, 4, 7, 8])
    labels = pd.Series([0, 1, 0, 1], index=raw.index)
    encoder = BaselineFeatures(0.5, 0.0, 1.0)
    with pytest.raises(ValueError, match="标签索引"):
        encoder.fit(raw, labels.iloc[::-1])
    encoder.fit(raw, labels)
    dest = tmp_path / "categories.joblib"
    joblib.dump(encoder, dest)
    encoded = joblib.load(dest).transform(raw)
    assert encoded.shape == (4, 4)
    assert encoded.index.equals(raw.index)
    assert encoded.sum(axis=0).tolist() == [1] * 4
    assert encoded.sum(axis=1).tolist() == [1] * 4


def test_reject_single_class_in_internal_holdout(tmp_path: Path) -> None:
    cfg = load_config(["data=logistics", "model.split.test_size=0.1"])
    cfg.paths.artifacts_dir = str(tmp_path / "artifacts")
    cfg.data.path = str(tmp_path / "imbalanced.csv")
    # 2 个正例按 90% 训练比例取整后都会落在训练集。
    pd.DataFrame({"signal": range(100), "Maintenance_Required": [0] * 98 + [1, 1]}).to_csv(
        cfg.data.path, index=False
    )
    with pytest.raises(ValueError, match="留出集缺少"):
        run(cfg)
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("indicator", [False, True])
def test_median_pipeline_treats_object_number_and_single_na_as_numeric(indicator) -> None:
    # 整列包含数字和 pd.NA。缺测应填充数值中位数 3，不能将这些数字独热编码。
    data = pd.DataFrame({"sensor": [1, 3, pd.NA, 7]}, dtype=object)
    features = BaselineFeatures(0.5, 0, 1, add_indicator=indicator).fit(
        data, np.array([0, 1, 0, 1])
    )
    probe = pd.DataFrame({"sensor": [pd.NA]}, index=[17], dtype=object)
    result = features.transform(probe)
    assert result.index.tolist() == [17]
    assert result.to_numpy().tolist() == ([[3, 1]] if indicator else [[3]])
    assert probe.at[17, "sensor"] is pd.NA


def test_invalid_supervised_labels_preserve_the_previous_numeric_contract() -> None:
    data = pd.DataFrame({"sensor": [1.0, 2.0, 4.0, 8.0]})
    labels = np.array([0, 1, 0, 1])
    features = BaselineFeatures(0.5, 0, 1).fit(data, labels)
    for invalid in (
        np.ma.array(labels, mask=[True, False, False, False]),
        labels.astype(complex),
        labels[:, None],
        np.array([0, 1, 2, 1]),
    ):
        with pytest.raises(ValueError, match="分类标签"):
            features.fit(data.rename(columns={"sensor": "replacement"}), invalid)
        # 不合法的重训不得覆盖原始列名或中位数。
        probe = pd.DataFrame({"sensor": [pd.NA]}, dtype=object)
        assert features.transform(probe)["numeric__sensor"].tolist() == [3.0]


@pytest.mark.parametrize(
    ("parameter", "message"),
    [
        ("missing_threshold", "缺失率阈值"),
        ("min_variance", "方差下限"),
        ("corr_threshold", "相关阈值"),
    ],
)
@pytest.mark.parametrize("invalid", [True, False])
def test_feature_thresholds_distinguish_booleans_from_numeric_endpoints(
    parameter, message, invalid
) -> None:
    train = pd.DataFrame({"sensor": [0, 2, 4, 6]})
    labels = pd.Series([0, 0, 1, 1])
    options = {"missing_threshold": 0.5, "min_variance": 0.0, "corr_threshold": 0.9}
    options[parameter] = int(invalid)
    valid = BaselineFeatures(**options).fit(train, labels)
    assert valid.transform(train)["numeric__sensor"].tolist() == [0, 2, 4, 6]
    options[parameter] = invalid
    with pytest.raises(ValueError, match=message):
        BaselineFeatures(**options).fit(train, labels)


def test_failed_refit_keeps_the_last_valid_feature_contract() -> None:
    # 5 和 20 是列标识，去掉全空列后 20 对应位置 0。
    data = pd.DataFrame({5: [np.nan] * 4, 20: [2.0, 4.0, 6.0, 8.0]})
    labels = pd.Series([0, 0, 1, 1])
    features = BaselineFeatures(0.5, 0.0, 0.9).fit(data, labels)
    probe = pd.DataFrame({20: [np.nan, 8.0]})
    assert features.transform(probe).to_numpy().tolist() == [[5.0], [8.0]]
    with pytest.raises(ValueError, match="没有可用特征"):
        features.fit(pd.DataFrame({"other": [1] * 4}), labels)
    assert features.transform(probe).to_numpy().tolist() == [[5.0], [8.0]]


@pytest.mark.parametrize("invalid", [True, False, "0.5", None, 1.01])
def test_fixed_threshold_checked_before_input_access(invalid, tmp_path: Path) -> None:
    cfg = load_config(["data=vehicle_maintenance"])
    cfg.data.path = str(tmp_path / "not-read.csv")
    cfg.evaluate.threshold = invalid
    with pytest.raises(ValueError, match="阈值"):
        run(cfg)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("evaluate.threshold_grid.count=2.5", "候选数"),
        ("evaluate.threshold_grid.start=false", "阈值"),
        ("evaluate.oof_folds=1", "折数"),
    ],
)
def test_invalid_aps_search_is_rejected_before_fitting(override, message, tmp_path: Path) -> None:
    cfg = load_config(["data=scania_aps", override])
    cfg.paths.data_dir = str(tmp_path)
    with pytest.raises(ValueError, match=message):
        run(cfg)


def test_legacy_aps_float_cost_must_still_match_the_error_counts(tmp_path: Path) -> None:
    cfg = load_config(["data=scania_aps"])
    cfg.paths.artifacts_dir = str(tmp_path)
    folder = tmp_path / "classification/scania_aps/baseline/previous"
    folder.mkdir(parents=True)
    manifest = {
        "run_id": "previous",
        "dataset": "scania_aps",
        "experiment": "baseline",
        "target": "class",
        "split": "official_aps_test",
        "threshold": 0.25,
        "config": {"model": {"name": "module_weights"}},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    counts = {"n_false_positives": 2, "n_false_negatives": 1}
    metrics = folder / "metrics.json"
    metrics.write_text(json.dumps({**counts, "total_cost": 520.0}), encoding="utf-8")
    report = read_report(cfg)
    assert report["metrics"]["total_cost"] == 520
    assert report["metrics_digest_verified"] is False
    metrics.write_text(json.dumps({**counts, "total_cost": 520.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="总分"):
        read_report(cfg)
