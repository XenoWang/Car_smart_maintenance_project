"""成本矩阵与评估指标的单元测试."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smart_maintenance.evaluate.metrics import (
    classification_summary,
    expected_calibration_error,
    find_cost_optimal_threshold,
    maintenance_cost,
)


def test_maintenance_cost_exact() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]
    cost, n_fp, n_fn = maintenance_cost(y_true, y_pred)
    assert (n_fp, n_fn) == (1, 1)
    assert cost == pytest.approx(10 + 500)


def test_masked_values_cannot_be_exposed_as_labels_probabilities_or_thresholds() -> None:
    # 底层值都是合法数值，丢弃掩码会把缺失标签当真值，甚至选中被遮蔽的阈值。
    labels = np.ma.array([0, 1], mask=[False, True])
    scores = np.ma.array([0.25, 0.75], mask=[False, True])
    with pytest.raises(ValueError, match="掩码"):
        maintenance_cost(labels, [0, 1])
    with pytest.raises(ValueError, match="掩码"):
        maintenance_cost([0, 1], labels)
    with pytest.raises(ValueError, match="掩码"):
        classification_summary([0, 1], [0, 1], scores)
    with pytest.raises(ValueError, match="掩码"):
        expected_calibration_error([0, 1], scores)
    with pytest.raises(ValueError, match="掩码"):
        find_cost_optimal_threshold([0, 1], scores)
    with pytest.raises(ValueError, match="掩码"):
        find_cost_optimal_threshold([0, 1], [0.25, 0.75], thresholds=scores)


def test_unmasked_arrays_retain_binary_cost_and_threshold_semantics() -> None:
    labels = np.ma.array([0, 1], mask=False)
    scores = np.ma.array([0.25, 0.75], mask=False)
    predictions = np.ma.array([1, 0], mask=False)
    grid = np.ma.array([0.25, 0.75], mask=False)
    # 阈值 0.25 多一次误报，阈值 0.75 恰好正确分离。两箱各自偏差 0.25。
    assert find_cost_optimal_threshold(labels, scores, thresholds=grid) == (0.75, 0.0)
    assert maintenance_cost(labels, predictions) == (510, 1, 1)
    assert expected_calibration_error(labels, scores, n_bins=2) == 0.25
    assert classification_summary(labels, predictions, scores)["roc_auc"] == 1.0


def test_perfect_prediction_zero_cost() -> None:
    y = [0, 1, 0, 1]
    cost, n_fp, n_fn = maintenance_cost(y, y)
    assert cost == 0 and n_fp == 0 and n_fn == 0


def test_classification_summary() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    s = classification_summary(y_true, y_pred, y_score=[0.1, 0.6, 0.7, 0.9])
    assert set(s) == {"precision", "recall", "f1", "roc_auc"}
    assert s == pytest.approx({"precision": 2 / 3, "recall": 1, "f1": 0.8, "roc_auc": 1})


def test_calibration_perfect() -> None:
    y = np.array([0, 1, 0, 1])
    p = np.array([0.05, 0.95, 0.05, 0.95])
    assert expected_calibration_error(y, p) == pytest.approx(0.05)


def test_calibration_miscalibrated() -> None:
    y = np.array([0, 0])
    p = np.array([0.9, 0.9])
    assert expected_calibration_error(y, p) == pytest.approx(0.9)


@pytest.mark.parametrize(
    "count", [np.int8(127), np.uint8(255), np.uint16(65535), 65537, 2**80]
)
def test_calibration_handles_integer_limits_and_huge_bin_counts(count) -> None:
    # 中间两个 0.5 同箱抵消，两侧各贡献 0.25，四条样本的加权误差为 1/8。
    labels = [0, 1, 0, 1]
    assert expected_calibration_error(labels, [0.25, 0.5, 0.5, 0.75], count) == 0.125


@pytest.mark.parametrize("count", [2**16, 2**17])
def test_calibration_bin_edges_and_closed_endpoints(count: int) -> None:
    # 全用二进制可精确表示的数。内部边界 0.5 属于右箱，1 和左侧半箱处同箱。
    half = 0.5 / count
    assert expected_calibration_error([1, 0], [0.5, 0.5 + half], count) == half / 2
    assert expected_calibration_error([1, 0], [0.0, half], count) == (1 - half) / 2
    assert expected_calibration_error([1, 0], [1 - half, 1.0], count) == (1 - half) / 2


def test_find_cost_optimal_threshold_separates_classes() -> None:
    """完全可分时: 最优阈值落在两类概率之间, 成本为 0."""
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0, 0.4, 50), np.linspace(0.6, 1.0, 50)])
    thr, cost = find_cost_optimal_threshold(y, p)
    assert 0.4 <= thr <= 0.6
    assert cost == 0


def test_find_cost_optimal_threshold_prefers_low_threshold() -> None:
    """低阈值产生两次误报，高阈值漏掉唯一正例。改变权重必须反转选择。"""
    labels = [0, 0, 1]
    scores = [0.6, 0.5, 0.4]
    grid = np.array([0.4, 0.7])
    assert find_cost_optimal_threshold(labels, scores, thresholds=grid) == (0.4, 20.0)
    assert find_cost_optimal_threshold(labels, scores, 1, 1, grid) == (0.7, 1.0)


def test_threshold_boundaries_and_grid_ties() -> None:
    # 0.01 间隔的旧网格无法分开这两个样本。
    assert find_cost_optimal_threshold([0, 1], [0.121, 0.122]) == (0.122, 0.0)
    assert find_cost_optimal_threshold([1], [0.0]) == (0.0, 0.0)
    assert find_cost_optimal_threshold([0], [0.999]) == (1.0, 0.0)
    assert find_cost_optimal_threshold(
        [0, 1], [0.1, 0.8], thresholds=np.array([0.8, 0.2])
    ) == (0.8, 0.0)


@pytest.mark.parametrize("invalid", [np.array([[0], [1]]), [1], [0, 0.5], [0, 2], [0, np.nan]])
def test_cost_rejects_broadcast_or_lossy_cast(invalid) -> None:
    with pytest.raises(ValueError):
        maintenance_cost(invalid, [0, 1])
    with pytest.raises(ValueError):
        maintenance_cost([0, 1], invalid)


@pytest.mark.parametrize("scores", [[0.4], [np.inf, 0.5], [-0.1, 0.8], [0.3, 1.2]])
def test_invalid_probability_input(scores) -> None:
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], scores)
    with pytest.raises(ValueError):
        find_cost_optimal_threshold([0, 1], scores)


@pytest.mark.parametrize(
    "invalid",
    [
        np.array([0 + 1j, 1 + 2j]),
        np.array([0, 1], dtype="timedelta64[ns]"),
        np.array([0, 1], dtype="datetime64[ns]"),
        np.array([0.1, pd.Timestamp("2026-01-01")], dtype=object),
    ],
)
def test_metrics_reject_lossy_scores_and_thresholds(invalid) -> None:
    # 强制转浮点会将前三种非法输入悄悄变为完美匹配的 [0, 1]。
    with pytest.raises(ValueError, match="实数"):
        expected_calibration_error([0, 1], invalid)
    with pytest.raises(ValueError, match="实数"):
        classification_summary([0, 1], [0, 1], invalid)
    with pytest.raises(ValueError, match="实数"):
        find_cost_optimal_threshold([0, 1], invalid)
    with pytest.raises(ValueError, match="实数"):
        find_cost_optimal_threshold([0, 1], [0.2, 0.8], thresholds=invalid)


def test_numeric_ranking_scores_do_not_require_probability_bounds() -> None:
    # AUC 只依赖排序，两条正例的分数都严格高于两条负例。
    ranks = pd.Series([-4, 3, -2, 5], dtype="Float64")
    result = classification_summary([0, 1, 0, 1], [0, 1, 0, 1], ranks)
    assert result["roc_auc"] == 1.0


def test_rejects_empty_grid_negative_cost_and_zero_bins() -> None:
    with pytest.raises(ValueError):
        find_cost_optimal_threshold([1], [0.1], thresholds=np.array([]))
    with pytest.raises(ValueError):
        maintenance_cost([1], [0], cost_fn=-1)
    with pytest.raises(ValueError):
        expected_calibration_error([1], [0.1], n_bins=0)


def test_metrics_refuse_misaligned_sample_identity() -> None:
    labels = pd.Series([0, 1], index=["a", "b"])
    reversed_rows = labels.iloc[::-1]
    assert maintenance_cost(labels, labels.copy()) == (0.0, 0, 0)
    with pytest.raises(ValueError, match="样本顺序"):
        maintenance_cost(labels, reversed_rows)
    with pytest.raises(ValueError, match="样本顺序"):
        classification_summary(labels, labels, reversed_rows)
    with pytest.raises(ValueError, match="样本顺序"):
        classification_summary([0, 1], labels, reversed_rows)
    with pytest.raises(ValueError, match="样本顺序"):
        expected_calibration_error(labels, reversed_rows)
    with pytest.raises(ValueError, match="样本顺序"):
        find_cost_optimal_threshold(labels, reversed_rows)


def test_nonnegative_integer_costs_cannot_wrap_around_to_negative() -> None:
    # 低阈值有两次误报，总分 2**63。高阈值仅漏一次，总分 1。
    threshold, cost = find_cost_optimal_threshold(
        [0, 0, 1], [0.7, 0.6, 0.5], 2**62, 1, np.array([0.5, 0.8])
    )
    assert (threshold, cost) == (0.8, 1.0)
    with pytest.raises(ValueError, match="超出"):
        maintenance_cost([0, 0], [1, 1], cost_fp=1e308)
