"""用合成表核对传给图表的数据，绘图外观不在验收范围内。"""

import runpy
from pathlib import Path

import pandas as pd
import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.fixture
def plots(monkeypatch, tmp_path):
    monkeypatch.setenv("SM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 对照报告可能已导入 Matplotlib，此时只设置环境变量无法切换现有后端。
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    with plt.rc_context():
        yield sns


def test_vehicle_correlations_omit_numeric_target_and_excluded_column(
    plots, tmp_path: Path, monkeypatch
) -> None:
    folder = tmp_path / "vehicle-maintenance-data"
    folder.mkdir()
    pd.DataFrame(
        {
            "Need_Maintenance": [0, 1, 0, 1],
            "Warranty_Expiry_Date": [1, 2, 3, 4],
            "mileage": [50, 100, 150, 200],
            "fuel": [4, 3, 2, 1],
        }
    ).to_csv(folder / "vehicle_maintenance_data.csv", index=False)
    matrices = []
    monkeypatch.setattr(plots, "histplot", lambda **kwargs: None)
    monkeypatch.setattr(plots, "heatmap", lambda matrix, **kw: matrices.append(matrix))
    runpy.run_path(str(NOTEBOOKS / "01_eda_vehicle_maintenance.py"))
    (correlation,) = matrices
    assert set(correlation.columns) == set(correlation.index) == {"mileage", "fuel"}
    assert correlation.loc["mileage", "fuel"] == pytest.approx(-1)


def test_vehicle_eda_rejects_string_exclusion_before_reading(plots, monkeypatch) -> None:
    from smart_maintenance import config
    from smart_maintenance.data import loaders

    cfg = config.load_config(["data=vehicle_maintenance"])
    cfg.data.drop_columns = "Warranty_Expiry_Date"
    monkeypatch.setattr(config, "load_config", lambda overrides: cfg)

    def unexpected_read(*args, **kwargs):
        pytest.fail("invalid exclusions must stop the notebook before reading vehicle data")

    monkeypatch.setattr(loaders, "load_vehicle_maintenance", unexpected_read)
    with pytest.raises(ValueError, match="drop_columns"):
        runpy.run_path(str(NOTEBOOKS / "01_eda_vehicle_maintenance.py"))


def test_aps_eda_uses_training_sensors_only(plots, tmp_path: Path, monkeypatch, capsys) -> None:
    # 只提供训练文件。数值型标签会暴露直接选择全部数值列的错误。
    folder = tmp_path / "scania-aps"
    folder.mkdir()
    pd.DataFrame(
        {
            "class": [0, 1, 0, 1],
            "sensor_a": [1, 2, 3, 4],
            "sensor_b": [1, None, None, None],
        }
    ).to_csv(folder / "aps_failure_training_set.csv", index=False, na_rep="na")
    curves = []
    missing = []
    monkeypatch.setattr(plots, "kdeplot", lambda **kw: curves.append((kw["x"], kw["hue"])))
    monkeypatch.setattr(pd.Series, "hist", lambda s, **kw: missing.append(s.to_dict()))
    runpy.run_path(str(NOTEBOOKS / "02_eda_scania_aps.py"))
    assert curves == [("sensor_a", "class"), ("sensor_b", "class")]
    assert missing == [{"sensor_a": 0.0, "sensor_b": 0.75}]
    assert "总成本 1000" in capsys.readouterr().out  # 全负基准漏报两次，每次 500 分。
