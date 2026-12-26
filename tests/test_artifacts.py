"""离线检查产物发布和追踪终态，外部追踪服务使用替身。"""

import json
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pandas as pd
import pytest
from typer.testing import CliRunner

from smart_maintenance.cli import app
from smart_maintenance.config import load_config
from smart_maintenance.pipeline import run as run_classification
from smart_maintenance.utils import io, mlflow


def test_failed_serialization_preserves_prior_artifacts(tmp_path: Path, monkeypatch) -> None:
    record = tmp_path / "report.json"
    model = tmp_path / "model.joblib"
    record.write_bytes(b'{"previous": 1}')
    model.write_bytes(b"previous model")
    with pytest.raises(ValueError):
        io.save_json({"result": float("nan")}, record)

    def interrupted_dump(obj, path):
        path.write_bytes(b"incomplete")
        raise OSError("interrupted")

    monkeypatch.setattr(io.joblib, "dump", interrupted_dump)
    with pytest.raises(OSError, match="interrupted"):
        io.save_artifact({"value": 2}, model)
    assert record.read_bytes() == b'{"previous": 1}'
    assert model.read_bytes() == b"previous model"
    assert set(tmp_path.iterdir()) == {record, model}
    io.save_json({"result": 5}, record)
    assert json.loads(record.read_bytes()) == {"result": 5}


def test_recommend_cli_writes_demo_under_configured_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SM_ARTIFACTS_DIR", str(tmp_path / "new"))
    result = CliRunner().invoke(app, ["recommend"])
    assert result.exit_code == 0, result.output
    table = pd.read_csv(tmp_path / "new/recommendations_demo.csv")
    assert len(table) == 24
    assert not table.duplicated(["module", "score"]).any()
    oil = table.loc[table["module"] == "engine_oil"].sort_values("score")
    assert oil["adjusted_km"].tolist() == [8200, 10000, 11800]


def test_train_then_evaluate_with_quiet_logging(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "data/vehicle-maintenance-data"
    data.mkdir(parents=True)
    artifacts = tmp_path / "artifacts"
    monkeypatch.setenv("SM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SM_ARTIFACTS_DIR", str(artifacts))
    # 无噪声的两个簇，日期字段两端的空格不能绕过配置中的列剔除。
    rows = pd.DataFrame(
        {
            "signal": [0, 100] * 50,
            " Last_Service_Date ": [f"day-{i}" for i in range(100)],
            "Need_Maintenance": [0, 1] * 50,
        }
    )
    rows.to_csv(data / "vehicle_maintenance_data.csv", index=False)
    runner = CliRunner()
    options = ["-o", "logging.level=WARNING", "-o", "experiment.name=offline"]
    training = runner.invoke(
        app, ["train", *options, "-o", "model.n_estimators=5", "-o", "model.n_jobs=1"]
    )
    assert training.exit_code == 0, training.output
    root = artifacts / "classification/vehicle_maintenance/offline"
    (directory,) = root.iterdir()
    manifest_path = directory / "manifest.json"
    original = manifest_path.read_bytes()
    manifest = json.loads(original)
    assert manifest["required_raw_columns"] == ["signal"]
    assert (manifest["train_rows"], manifest["test_rows"]) == (80, 20)
    result = runner.invoke(app, ["evaluate", *options])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["run_id"] == directory.name
    assert report["experiment"] == "offline"
    assert report["metrics"] == {"n_false_positives": 0, "n_false_negatives": 0}
    assert report["metrics_digest_verified"] is True

    # 无摘要旧清单仍能查询，提示不得混入标准输出的 JSON。
    del manifest["metrics_sha256"]
    try:
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        legacy = runner.invoke(app, ["evaluate", *options])
        assert legacy.exit_code == 0, legacy.output
        assert json.loads(legacy.stdout)["metrics_digest_verified"] is False
        assert "旧清单" in legacy.stderr
    finally:
        manifest_path.write_bytes(original)


def test_tracking_rejects_string_switch_without_contacting_tracker(tmp_path: Path, monkeypatch) -> None:
    tracker = MagicMock()
    monkeypatch.setattr(mlflow, "mlflow", tracker)
    cfg = load_config(["data=logistics"])
    cfg.paths.artifacts_dir = str(tmp_path / "output")
    cfg.data.path = str(tmp_path / "missing.csv")
    cfg.experiment.mlflow_enabled = "false"
    # 错误的配置应在读取训练数据或创建跟踪会话之前失败。
    with pytest.raises(ValueError, match="mlflow_enabled"):
        run_classification(cfg)
    with pytest.raises(ValueError, match="mlflow_enabled"), mlflow.start_run(
        "offline", "unused", enabled="false"
    ):
        pytest.fail("非布尔字符串不得进入跟踪上下文")
    with mlflow.start_run("offline", "unused", enabled=False):
        mlflow.log_metrics({"fp": 1})
        mlflow.log_params({"name": "offline"})
    assert tracker.mock_calls == []
    assert not (tmp_path / "output").exists()


def test_tracking_receives_real_exception_without_masking_it(monkeypatch) -> None:
    tracker = Mock()
    run = MagicMock()
    tracker.start_run.return_value = run
    monkeypatch.setattr(mlflow, "mlflow", tracker)
    error = ValueError("training aborted")
    run.__exit__.side_effect = OSError("tracker unavailable")
    with pytest.raises(ValueError) as exc, mlflow.start_run("offline", "unused"):
        raise error
    assert exc.value is error
    kind, value, trace = run.__exit__.call_args.args
    assert kind is ValueError and value is error and trace is not None
    mlflow.log_metrics({"ignored": 5})
    tracker.log_metrics.assert_not_called()
    run.__exit__.side_effect = None
    with mlflow.start_run("offline", "unused"):
        mlflow.log_metrics({"fp": 3})
    tracker.log_metrics.assert_called_once_with({"fp": 3})
    run.__exit__.assert_called_with(None, None, None)
