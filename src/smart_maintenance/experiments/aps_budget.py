"""只用同一外层训练部分的两组内层折外预测，按 A2 误报预算选择阈值。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from smart_maintenance.evaluate.metrics import _probabilities, decision_threshold


def choose_budget_threshold(
    reference: pd.DataFrame, candidate: pd.DataFrame, reference_threshold: float
) -> dict[str, Any]:
    """在误报不超过 A2 时，依次最小化漏报数、误报数和阈值。"""
    keys = ["row_id", "inner_fold", "label"]
    required = {*keys, "probability"}
    for table in (reference, candidate):
        if not table.columns.is_unique or not required.issubset(table.columns):
            raise ValueError("内层折外预测缺少必需字段或存在重名列")
        if not table["row_id"].is_unique or table[keys].isna().any().any():
            raise ValueError("内层折外预测的行号必须唯一，行号、折号和标签不能为空")
        for field, minimum in (("row_id", 0), ("inner_fold", 1)):
            column = table[field]
            if not pd.api.types.is_integer_dtype(column) or (column < minimum).any():
                raise ValueError("内层折外预测需要非负整数行号和正整数折号")
        if set(table["label"].unique()) != {0, 1}:
            raise ValueError("内层折外预测必须同时包含 0 和 1 两类标签")
    if not all(np.array_equal(reference[key], candidate[key]) for key in keys):
        raise ValueError("A2 与候选的内层行号、折号和标签必须逐行一致")

    labels = reference["label"].to_numpy()
    baseline = _probabilities(reference["probability"])
    scores = _probabilities(candidate["probability"])
    threshold = decision_threshold(reference_threshold)
    budget = int(np.count_nonzero((labels == 0) & (baseline >= threshold)))

    # 相同分数必须整体判定。左侧插入点只计严格小于阈值的样本。
    thresholds = np.unique(np.r_[0.0, scores, 1.0])
    negatives = np.sort(scores[labels == 0])
    positives = np.sort(scores[labels == 1])
    fp = len(negatives) - np.searchsorted(negatives, thresholds, side="left")
    fn = np.searchsorted(positives, thresholds, side="left")
    valid = np.flatnonzero(fp <= budget)
    if not valid.size:
        # 即使阈值为 1，分数恰为 1 的负例仍会误报。
        return {"threshold": None, "fp_budget": budget, "inner_fp": None, "inner_fn": None}

    order = np.lexsort((thresholds[valid], fp[valid], fn[valid]))
    best = valid[order[0]]
    return {
        "threshold": float(thresholds[best]),
        "fp_budget": budget,
        "inner_fp": int(fp[best]),
        "inner_fn": int(fn[best]),
    }
