"""模型增量训练与持久化的单元测试."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.data.preprocessing import prepare_binary_dataset
from smart_maintenance.models.driving_score import DrivingScoreModel
from smart_maintenance.models.module_weights import ModuleWeightModel
from smart_maintenance.models.survival import SurvivalModel


def test_incremental_training_appends_trees(vehicle_df: pd.DataFrame) -> None:
    """incremental_fit 在现有森林上追加新树, 而非从零重建."""
    X, y = prepare_binary_dataset(vehicle_df, target="Need_Maintenance")
    model = ModuleWeightModel(n_estimators=10)
    model.fit(X, y)
    assert model.n_estimators_trained == 10
    model.incremental_fit(X, y, n_estimators_add=10)  # 增强训练
    assert model.n_estimators_trained == 20


def test_small_unsigned_increment_does_not_wrap_forest_size() -> None:
    labels = pd.Series([0, 1] * 16)
    data = pd.DataFrame({"signal": labels})
    model = ModuleWeightModel(n_estimators=250, max_depth=1, class_weight=None).fit(data, labels)
    # 250 + 10 跨过 uint8 上限，下一次从已超过 255 的树数继续追加。
    assert model.n_estimators_trained == 250
    model.incremental_fit(data, labels, np.uint8(10))
    assert model.n_estimators_trained == 260
    with pytest.raises(ValueError, match="正增量"):
        model.incremental_fit(data, labels, np.uint8(0))
    model.incremental_fit(data, labels, np.uint8(1))
    assert model.n_estimators_trained == 261
    assert model.predict(data).tolist() == labels.tolist()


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


def test_feature_contributions_follow_the_refitted_forest() -> None:
    # 每次都只有一列可以产生分裂，交换常量列后旧解释器必须失效。
    labels = pd.Series([0, 1] * 32)
    first = pd.DataFrame({"a": labels, "b": 0})
    second = pd.DataFrame({"a": 0, "b": labels})
    model = ModuleWeightModel(n_estimators=5, warm_start=False).fit(first, labels)
    assert model.module_weights(first) == pytest.approx({"a": 1.0, "b": 0.0})
    # 解释样本与本次背景都是全零，没有可归一化的差异。
    with pytest.raises(ValueError, match="归一化"):
        model.module_weights(first.loc[labels == 0])
    model.fit(second, labels)
    assert model.module_weights(second) == pytest.approx({"a": 0.0, "b": 1.0})
    with pytest.raises(ValueError, match="warm_start"):
        model.incremental_fit(second, labels, 2)


def test_ordinary_refit_does_not_keep_old_predictions() -> None:
    labels = pd.Series([0, 1] * 32)
    data = pd.DataFrame({"signal": labels, "other": 0})
    model = ModuleWeightModel(n_estimators=5, class_weight=None).fit(data, labels)
    assert model.predict(data).tolist() == labels.tolist()
    with pytest.raises(ValueError, match="特征顺序"):
        model.incremental_fit(data[["other", "signal"]], labels, 2)
    with pytest.raises(ValueError, match="类别集合"):
        model.incremental_fit(data, labels * 0, 2)
    model.incremental_fit(data, labels, 2)
    assert model.n_estimators_trained == 7
    model.fit(data, 1 - labels)
    assert model.n_estimators_trained == 5
    assert model.predict(data).tolist() == (1 - labels).tolist()


def test_constant_wear_target_is_unscorable() -> None:
    with pytest.raises(ValueError, match="常量"):
        DrivingScoreModel().fit(pd.DataFrame({"speeding_ratio": [0.1, 0.9]}), pd.Series([1, 1]))


def test_survival_restricted_time_with_one_event() -> None:
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0]}, index=[7, 8, 9])
    labels = pd.DataFrame({"event": [1, 0, 0], "duration": [4, 8, 12]}, index=data.index)
    model = SurvivalModel().fit(data, labels)
    # 唯一事件在第 4 天。此前生存率恒为 1，第 8 和 12 天是删失。
    expected = pd.Series([4.0, 4.0, 4.0], index=data.index)
    pd.testing.assert_series_equal(model.expected_time_to_service(data), expected)
    with pytest.raises(ValueError, match="event"):
        model.fit(data, labels.assign(event=[1, 2, 0]))


def test_survival_named_array_uses_step_integral() -> None:
    data = pd.DataFrame({"x": [0.0, 0.0, 0.0]})
    labels = np.array(
        [(2, 1), (5, 1), (8, 0)], dtype=[("duration_days", float), ("event", int)]
    )
    model = SurvivalModel().fit(data, labels)
    # 三个相同风险个体，首次事件的累计风险为 1/3，直到第 5 天才再次变化。
    expected = 2 + 3 * math.exp(-1 / 3)
    assert model.expected_time_to_service(data).tolist() == pytest.approx([expected] * 3)


def test_multiple_targets_do_not_replace_single_output_models() -> None:
    target = pd.Series([0, 1] * 24)
    data = pd.DataFrame({"signal": target})
    multi = pd.DataFrame({"a": target, "b": 1 - target})
    forest = ModuleWeightModel(n_estimators=5, class_weight=None).fit(data, target)
    score = DrivingScoreModel().fit(data, target)
    before = score.predict(data)
    with pytest.raises(ValueError, match="一维"):
        forest.fit(data, multi)
    with pytest.raises(ValueError, match="一维"):
        forest.incremental_fit(data, multi, 2)
    with pytest.raises(ValueError, match="一维"):
        score.fit(data, multi)
    assert forest.n_estimators_trained == 5
    assert forest.predict(data).tolist() == target.tolist()
    pd.testing.assert_series_equal(score.predict(data), before)
    forest.threshold = np.nan
    with pytest.raises(ValueError, match="阈值"):
        forest.predict(data)


def test_score_target_span_cannot_wrap_as_signed_integer() -> None:
    data = pd.DataFrame({"signal": [-1.0, 1.0]})
    target = pd.Series([-(2**62), 2**62], dtype="int64")
    scores = DrivingScoreModel(alpha=0).fit(data, target).predict(data)
    np.testing.assert_allclose(scores, [1.0, 0.0], atol=1e-12)  # 单列无正则，端点可精确拟合


def test_failed_increment_does_not_consume_the_next_tree_budget() -> None:
    labels = pd.Series([0, 1] * 24)
    data = pd.DataFrame({0: labels, 1: 0})
    model = ModuleWeightModel(n_estimators=5, class_weight=None).fit(data, labels)
    with pytest.raises(ValueError, match="特征"):
        model.predict(data[[1, 0]])
    with pytest.raises(ValueError):
        model.incremental_fit(data.iloc[:-1], labels, 3)
    # 同索引但数值无效，确保也覆盖进入估计器后才失败的情况。
    invalid = data.astype(float)
    invalid.iloc[0, 0] = np.inf
    with pytest.raises(ValueError):
        model.incremental_fit(invalid, labels, 3)
    assert model.n_estimators_trained == 5
    model.incremental_fit(data, labels, 2)
    assert model.n_estimators_trained == 7
    assert model.predict(data).tolist() == labels.tolist()


def test_failed_score_refit_preserves_predictions_and_rejects_wrong_model(tmp_path: Path) -> None:
    data = pd.DataFrame({"signal": [0.0, 1.0, 2.0, 3.0]})
    model = DrivingScoreModel().fit(data, pd.Series([0.0, 0.25, 0.75, 1.0]))
    before = model.predict(data)
    assert before.iloc[0] > before.iloc[-1]
    with pytest.raises(ValueError):
        model.fit(data + 1000, pd.Series([0.0, 1.0]))
    invalid = data + 1000
    invalid.loc[0, "signal"] = np.nan
    with pytest.raises(ValueError):
        model.fit(invalid, pd.Series([0.0, 0.25, 0.75, 1.0]))
    pd.testing.assert_series_equal(model.predict(data), before)
    destination = tmp_path / "driver.joblib"
    model.save(destination)
    with pytest.raises(TypeError, match="类型不匹配"):
        SurvivalModel.load(destination)


def test_invalid_wear_types_preserve_score_direction_and_schema() -> None:
    data = pd.DataFrame({"signal": [0.0, 1.0, 2.0]})
    model = DrivingScoreModel(alpha=0).fit(data, pd.Series([0, 1, 2], dtype="Float64"))
    # 无正则单变量精确拟合，标准化后取反应为 1、0.5、0。
    for invalid in (
        pd.Series([3 + 1j, 2 + 1j, 1 + 1j]),
        pd.Series(pd.date_range("2026-01-01", periods=3)),
        pd.Series(pd.to_timedelta([1, 2, 3], unit="D")),
    ):
        with pytest.raises(ValueError, match="实数"):
            model.fit(data.rename(columns={"signal": "other"}), invalid)
        np.testing.assert_allclose(model.predict(data), [1.0, 0.5, 0.0], atol=1e-12)


def test_survival_requires_unambiguous_numeric_days_and_preserves_refit_state() -> None:
    data = pd.DataFrame({"signal": [0.0, 1.0, 2.0]})
    labels = pd.DataFrame(
        {"duration": [4, 8, 12], "duration_days": [4.0, 8.0, 12.0], "event": [1, 0, 0]}
    )
    model = SurvivalModel().fit(data, labels)
    # 两列同义，唯一事件在第 4 天。无效重训不能改变已保存的积分上限。
    assert model.expected_time_to_service(data).tolist() == [4.0] * 3
    with pytest.raises(ValueError, match="不一致"):
        model.fit(data, labels.assign(duration_days=[5, 8, 12]))
    for invalid in (
        labels.assign(duration_days=pd.to_timedelta([4, 8, 12], unit="D")),
        labels.drop(columns="duration_days").assign(duration=pd.date_range("2026-01-01", periods=3)),
        labels.drop(columns="duration").assign(duration_days=[5 + 1j, 8, 12]),
    ):
        with pytest.raises(ValueError, match="实数"):
            model.fit(data.rename(columns={"signal": "other"}), invalid)
        assert model.expected_time_to_service(data).tolist() == [4.0] * 3


def test_survival_event_mask_and_complex_values_cannot_replace_model() -> None:
    data = pd.DataFrame({"signal": [0.0, 1.0, 2.0]})
    labels = np.array(
        [(4, 1), (8, 0), (12, 0)], dtype=[("duration", float), ("event", int)]
    )
    model = SurvivalModel().fit(data, labels)
    # 事件的底层数值都是合法的 0 或 1，掩码和复数类型不允许被静默丢弃。
    masked = np.ma.array(labels, mask=[(False, True), (False, False), (False, False)])
    complex_events = pd.DataFrame(
        {"duration": [1, 2, 3], "event": [1 + 0j, 0j, 0j]}
    )
    for invalid in (masked, complex_events):
        with pytest.raises(ValueError, match="event"):
            model.fit(data.rename(columns={"signal": "replacement"}), invalid)
        # 唯一事件在第 4 天，失效重训不能改写原来的输入和积分上限。
        assert model.expected_time_to_service(data).tolist() == [4.0] * 3


def test_failed_cox_refit_preserves_fitted_schema_and_time_grid() -> None:
    data = pd.DataFrame({"age": [0.0, 1.0, 2.0]})
    labels = pd.DataFrame({"duration": [4, 8, 12], "event": [1, 0, 0]})
    model = SurvivalModel().fit(data, labels)
    with pytest.raises(ValueError):
        model.fit(data.rename(columns={"age": "other"}), labels.assign(event=0))
    assert model.expected_time_to_service(data).tolist() == [4.0, 4.0, 4.0]


def test_independent_models_reject_shuffled_targets() -> None:
    data = pd.DataFrame({"signal": [0.0, 1.0, 2.0, 3.0]}, index=[40, 20, 10, 30])
    labels = pd.Series([0, 0, 1, 1], index=data.index)
    misaligned = labels.iloc[::-1]
    forest = ModuleWeightModel(n_estimators=5, class_weight=None)
    with pytest.raises(ValueError, match="索引"):
        forest.fit(data, misaligned)
    forest.fit(data, labels)
    with pytest.raises(ValueError, match="索引"):
        forest.incremental_fit(data, misaligned, 2)
    assert forest.n_estimators_trained == 5
    with pytest.raises(ValueError, match="索引"):
        DrivingScoreModel().fit(data, misaligned)
    survival = pd.DataFrame({"duration": [1, 2, 3, 4], "event": misaligned})
    with pytest.raises(ValueError, match="索引"):
        SurvivalModel().fit(data, survival)


def test_saved_model_rejects_reordered_integer_columns(tmp_path: Path) -> None:
    data = pd.DataFrame({12: [0.0, 1.0, 2.0, 3.0], 7: [0.0, 1.0, 0.0, 1.0]})
    driver = DrivingScoreModel().fit(data, pd.Series([0.0, 0.25, 0.75, 1.0]))
    file = tmp_path / "score.joblib"
    driver.save(file)
    loaded = DrivingScoreModel.load(file)
    with pytest.raises(ValueError, match="顺序"):
        loaded.predict(data[[7, 12]])
    events = pd.DataFrame({"duration": [4, 6, 7, 8], "event": [1, 0, 0, 0]})
    survival = SurvivalModel().fit(data, events)
    assert survival.expected_time_to_service(data).tolist() == [4.0] * 4
    with pytest.raises(ValueError, match="顺序"):
        survival.risk_scores(data[[7, 12]])
    with pytest.raises(ValueError, match="顺序"):
        survival.expected_time_to_service(data[[7, 12]])
