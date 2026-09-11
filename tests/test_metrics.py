"""成本矩阵与评估指标的单元测试."""

from __future__ import annotations

import numpy as np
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


def test_perfect_prediction_zero_cost() -> None:
    y = [0, 1, 0, 1]
    cost, n_fp, n_fn = maintenance_cost(y, y)
    assert cost == 0 and n_fp == 0 and n_fn == 0


def test_classification_summary() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    s = classification_summary(y_true, y_pred, y_score=[0.1, 0.6, 0.7, 0.9])
    assert set(s) == {"precision", "recall", "f1", "roc_auc"}
    assert 0 <= s["roc_auc"] <= 1


def test_calibration_perfect() -> None:
    y = np.array([0, 1, 0, 1])
    p = np.array([0.05, 0.95, 0.05, 0.95])
    assert expected_calibration_error(y, p) < 0.1


def test_calibration_miscalibrated() -> None:
    y = np.array([0, 0])
    p = np.array([0.9, 0.9])
    assert expected_calibration_error(y, p) > 0.5


def test_find_cost_optimal_threshold_separates_classes() -> None:
    """完全可分时: 最优阈值落在两类概率之间, 成本为 0."""
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0, 0.4, 50), np.linspace(0.6, 1.0, 50)])
    thr, cost = find_cost_optimal_threshold(y, p)
    assert 0.4 <= thr <= 0.6
    assert cost == 0


def test_find_cost_optimal_threshold_prefers_low_threshold() -> None:
    """漏检成本 50 倍于误检 → 最优阈值偏向更低值 (更激进召回)."""
    y = np.array([0] * 90 + [1] * 10)
    p = np.concatenate([np.linspace(0, 0.2, 90), np.linspace(0.4, 0.9, 10)])
    thr, cost = find_cost_optimal_threshold(y, p)
    assert thr < 0.5
    assert cost == 0
