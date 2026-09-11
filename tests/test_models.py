"""模型增量训练与持久化的单元测试."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from smart_maintenance.data.preprocessing import prepare_binary_dataset
from smart_maintenance.models.module_weights import ModuleWeightModel


def test_incremental_training_appends_trees(vehicle_df: pd.DataFrame) -> None:
    """incremental_fit 在现有森林上追加新树, 而非从零重建."""
    X, y = prepare_binary_dataset(vehicle_df, target="Need_Maintenance")
    model = ModuleWeightModel(n_estimators=10)
    model.fit(X, y)
    assert model.n_estimators_trained == 10
    model.incremental_fit(X, y, n_estimators_add=10)  # 增强训练
    assert model.n_estimators_trained == 20


def test_incremental_fit_requires_trained_model(vehicle_df: pd.DataFrame) -> None:
    X, y = prepare_binary_dataset(vehicle_df, target="Need_Maintenance")
    model = ModuleWeightModel(n_estimators=10)
    with pytest.raises(RuntimeError, match="尚未训练"):
        model.incremental_fit(X, y, n_estimators_add=10)


def test_save_load_roundtrip(vehicle_df: pd.DataFrame, tmp_path: Path) -> None:
    """保存后重新加载, 预测结果保持一致."""
    X, y = prepare_binary_dataset(vehicle_df, target="Need_Maintenance")
    model = ModuleWeightModel(n_estimators=10).fit(X, y)
    model.save(tmp_path / "model.joblib")

    loaded = ModuleWeightModel.load(tmp_path / "model.joblib")
    assert isinstance(loaded, ModuleWeightModel)
    assert loaded.n_estimators_trained == model.n_estimators_trained
    pd.testing.assert_series_equal(loaded.predict(X), model.predict(X))


def test_warm_start_disabled_rebuilds(vehicle_df: pd.DataFrame) -> None:
    """warm_start=False 时重复 fit 树数量不变 (从零重建)."""
    X, y = prepare_binary_dataset(vehicle_df, target="Need_Maintenance")
    model = ModuleWeightModel(n_estimators=10, warm_start=False)
    model.fit(X, y)
    assert model.n_estimators_trained == 10
    model.fit(X, y)
    assert model.n_estimators_trained == 10


def test_untrained_model_raises() -> None:
    model = ModuleWeightModel(n_estimators=10)
    with pytest.raises(AttributeError):
        _ = model.n_estimators_trained
