"""APS 直方图形状距离与独立的折外诊断。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from smart_maintenance.data.aps_features import (
    HISTOGRAM_GROUPS,
    bin_names,
    derived_names,
    histogram_features,
)


def _prototype(rows: np.ndarray) -> np.ndarray:
    # 先减去同一参照行再平均。全相同行精确产生零差，避免样本数量改变平局。
    anchor = rows[0]
    return anchor + (rows - anchor).mean(axis=0)


def _distances(rows: np.ndarray, prototype: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """等距分箱的归一化一维搬运距离和对称卡方距离。"""
    difference = rows - prototype
    emd = np.abs(np.cumsum(difference, axis=1)[:, :-1]).mean(axis=1)
    mass = rows + prototype
    terms = np.divide(difference**2, mass, out=np.zeros_like(rows), where=mass > 0)
    return emd, 0.5 * terms.sum(axis=1)


def _ratios(frame: pd.DataFrame, group: str) -> np.ndarray:
    """在填补之前检查原始分箱，整组无效的行保留缺失。"""
    for name in bin_names(group):
        if name not in frame:
            raise ValueError(f"缺少 APS 直方图字段 {name}")
        if pd.api.types.infer_dtype(frame[name], skipna=True) not in {
            "integer",
            "floating",
            "mixed-integer-float",
            "decimal",
            "empty",
        }:
            raise ValueError(f"直方图字段 {name} 必须为实数计数")
    features = histogram_features(frame, (group,))
    return features[derived_names(group)[1:]].to_numpy(dtype=float)


def shape_diagnostics(frame: pd.DataFrame, labels: pd.Series, folds: pd.Series) -> pd.DataFrame:
    """返回每行到负类原型的距离减去到正类原型的距离，正数表示更接近正类。

    每个原型只使用其他折同类样本的有效分布，各行等权。样本或任一原型
    缺失的组不参与平均。没有可比组时两个距离差均保留缺失。
    """
    if (
        not frame.index.is_unique
        or not frame.index.equals(labels.index)
        or not frame.index.equals(folds.index)
    ):
        raise ValueError("样本行号必须唯一，标签和折号索引必须与样本顺序一致")
    if not frame.columns.is_unique:
        raise ValueError("APS 输入字段必须唯一")
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError("形状诊断必须同时包含 0 和 1 两类标签")
    if folds.isna().any() or folds.nunique() < 2:
        raise ValueError("外层折号不能为空，至少需要两折")

    positive = labels.eq(1).to_numpy(dtype=bool)
    membership = folds.to_numpy()
    count = np.zeros(len(frame), dtype=int)
    margins = np.zeros((len(frame), 2), dtype=float)
    for group in HISTOGRAM_GROUPS:
        ratios = _ratios(frame, group)
        valid = np.isfinite(ratios).all(axis=1)
        for fold in folds.unique():
            held_out = membership == fold
            target = valid & held_out
            train = valid & ~held_out
            negatives, positives = train & ~positive, train & positive
            if not target.any() or not negatives.any() or not positives.any():
                continue
            rows = ratios[target]
            neg_emd, neg_chi = _distances(rows, _prototype(ratios[negatives]))
            pos_emd, pos_chi = _distances(rows, _prototype(ratios[positives]))
            margins[target, 0] += neg_emd - pos_emd
            margins[target, 1] += neg_chi - pos_chi
            count[target] += 1

    margins[count == 0] = np.nan
    np.divide(margins, count[:, None], out=margins, where=count[:, None] > 0)
    return pd.DataFrame(
        {"valid_groups": count, "emd_margin": margins[:, 0], "chi2_margin": margins[:, 1]},
        index=frame.index,
    )
