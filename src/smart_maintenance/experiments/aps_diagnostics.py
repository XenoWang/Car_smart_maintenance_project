"""在两次运行完成后回看共同漏报，不让历史错例进入拟合或选阈值。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from smart_maintenance.data.aps_features import histogram_features
from smart_maintenance.data.loaders import load_aps_table
from smart_maintenance.data.preprocessing import binarize_target
from smart_maintenance.experiments.aps_distance import STRATIFY_COLUMN
from smart_maintenance.experiments.aps_neighbors import neighborhood_rows
from smart_maintenance.experiments.aps_report import (
    NATIVE_ARMS,
    error_counts,
    joint_predictions,
    summarize,
    variants_for,
)
from smart_maintenance.experiments.aps_shapes import shape_diagnostics
from smart_maintenance.experiments.aps_store import (
    FOLD_FILES,
    REPORT_FILES,
    boost_parameters,
    check_strata,
    digest_file,
    digest_object,
    forest_parameters,
    read_fold_outputs,
    training_path,
    verify,
)
from smart_maintenance.pipeline import aps_threshold_grid
from smart_maintenance.utils.io import load_json


def _read_predictions(
    directory: Path, arms: tuple[str, ...], *, raw_frame: pd.DataFrame | None = None
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, Any]]:
    manifest = load_json(directory / "manifest.json")
    key = digest_object(manifest)
    if (
        manifest["run_id"] != directory.name
        or digest_file(directory / "splits.csv") != manifest["splits_sha256"]
    ):
        raise ValueError("归档目录或划分摘要不符")
    verify(directory, key, REPORT_FILES)
    summary = load_json(directory / "summary.json")
    if set(summary["groups"]) != set(arms):
        raise ValueError("必须分别提供已完成的 A3 和提升树对照归档")
    cfg = OmegaConf.create(manifest["config"])
    opts = cfg.ablation
    if variants_for(opts) != arms:
        raise ValueError("归档配置与声明的实验组不符")
    splits = pd.read_csv(directory / "splits.csv")
    if not np.array_equal(splits["row_id"], np.arange(opts.expected_train_rows)):
        raise ValueError("划分中的训练行号不完整")
    grid = aps_threshold_grid(cfg)
    params = boost_parameters(cfg) if "B1" in arms else None
    # 历史运行不能加载当前版本模型。以 A0 的全部留出记录为行级参照，
    # 再用每个内层文件的标签和冻结划分交叉核对。
    outer = range(1, opts.outer_folds + 1)
    reference = []
    for fold in outer:
        source = directory / "A0" / f"fold-{fold:02d}"
        verify(source, key, FOLD_FILES)
        reference.append(pd.read_csv(source / "predictions.csv", float_precision="round_trip"))
    rows = pd.concat(reference, ignore_index=True).sort_values("row_id").reset_index(drop=True)
    if not np.array_equal(rows["row_id"], splits["row_id"]) or not np.array_equal(
        rows["fold"], splits["outer_fold"]
    ):
        raise ValueError("预测表行号或折号与冻结划分不一致")
    tables: dict[str, pd.DataFrame] = {}
    results: dict[str, list[dict[str, Any]]] = {}
    derived_missing = (
        histogram_features(raw_frame).isna() if raw_frame is not None and "B3" in arms else None
    )
    if derived_missing is not None and raw_frame is not None and STRATIFY_COLUMN not in raw_frame:
        raise ValueError(f"分层诊断缺少字段 {STRATIFY_COLUMN}")
    for arm in arms:
        folds = []
        results[arm] = []
        for fold in outer:
            source = directory / arm / f"fold-{fold:02d}"
            if arm != "A0":
                verify(source, key, FOLD_FILES)
            membership = splits[f"inner_{fold}"]
            if not membership.eq(0).equals(splits["outer_fold"].eq(fold)) or set(membership) != set(
                range(cfg.evaluate.oof_folds + 1)
            ):
                raise ValueError("内层折号与外层划分不一致")
            table, info = read_fold_outputs(
                source,
                arm,
                fold,
                rows["label"],
                membership,
                rows["missing_fraction"],
                grid,
                opts.high_missing_fraction,
                params,
                forest_parameters(cfg),
            )
            if raw_frame is not None and derived_missing is not None and arm in ("B3", "B4"):
                check_strata(
                    info, rows["label"], membership > 0, raw_frame[STRATIFY_COLUMN], derived_missing
                )
            if (
                raw_frame is not None
                and arm == "N1"
                and info["density_features"]["required_raw"] != raw_frame.columns.tolist()
            ):
                raise ValueError("邻域密度字段顺序与本地训练表不符")
            folds.append(table)
            results[arm].append(info)
        tables[arm] = (
            pd.concat(folds, ignore_index=True).sort_values("row_id").reset_index(drop=True)
        )
    computed = summarize(tables, results, opts, manifest["seed"])
    # f5c6b2e 以前的首版提升树报告有时会将超限的附加结果标为 eligible。
    # 只允许已知旧版的这一处降级，原文件不改，其他字段仍须逐项相同。
    if (
        manifest["protocol"] == "aps-boost-v1"
        and manifest["source_sha256"]
        == "ee57756eaf940e3b55b3cd866a0c861d92ede88107318445dc7871b646745f53"
    ):
        for name in ("B0", "B1"):
            old = summary["groups"][name]["limited"]
            fresh = computed["groups"][name]["limited"]
            if (
                not fresh["within_limits"]
                and fresh.get("against_a2", {}).get("status") == "over_budget"
                and old.get("against_a2", {}).get("status") == "eligible"
            ):
                old["against_a2"]["status"] = "over_budget"
    if computed != summary:
        raise ValueError("归档汇总、限误报阈值或指标与逐折重算不一致")
    return manifest, tables, computed


def _shape_profile(
    frame: pd.DataFrame,
    labels: pd.Series,
    trial: pd.DataFrame,
    shared: pd.Series,
    limited: pd.Series,
    joint: pd.Series,
    cutoff: pd.Series,
    neighbors: bool = False,
) -> dict[str, Any]:
    profile = shape_diagnostics(frame, labels, trial["fold"])
    profile["observed"] = frame.count(axis=1)
    profile["score"] = trial["probability"]
    profile["joint_threshold"] = cutoff
    profile["fold"] = trial["fold"]
    profile["row_id"] = trial["row_id"]
    profile["limited_hit"] = limited
    profile["joint_hit"] = joint
    stats: dict[str, Any] = {}
    for category, mask in {
        "limited_misses": shared & ~limited,
        "limited_only": shared & limited & ~joint,
        "joint_recovered": shared & joint,
        "joint_true_positives": labels.eq(1) & joint,
        "negatives": labels.eq(0),
    }.items():
        group = profile.loc[mask]
        stats[category] = {
            "rows": len(group),
            "usable": int(group["valid_groups"].gt(0).sum()),
            "nearer_positive_emd": int(group["emd_margin"].gt(0).sum()),
            "nearer_positive_chi2": int(group["chi2_margin"].gt(0).sum()),
            "positive_both": int((group["emd_margin"].gt(0) & group["chi2_margin"].gt(0)).sum()),
        }
        for column in ("emd_margin", "chi2_margin", "observed", "score"):
            values = group[column].dropna()
            stats[category][f"median_{column}"] = float(values.median()) if len(values) else None
    result: dict[str, Any] = {
        "groups": stats,
        "rows": profile.loc[shared]
        .astype(object)
        .where(profile.loc[shared].notna(), None)
        .to_dict("records"),
    }
    if neighbors:
        ids = trial.loc[shared & ~limited, "row_id"].tolist()
        result["neighbors"] = neighborhood_rows(frame, labels, trial["fold"], ids)
    return result


def _compare_distance(
    directory: Path,
    prior: dict[str, Any],
    original: dict[str, pd.DataFrame],
    prior_joint: pd.Series,
    hard: pd.Series,
    *,
    b3: bool = False,
    b4: bool = False,
    raw_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    candidates: tuple[str, ...] = (
        NATIVE_ARMS if b4 else (("B1", "B2", "B3") if b3 else ("B1", "B2"))
    )
    manifest, trials, report = _read_predictions(
        directory.resolve(), ("A0", "A2", *candidates), raw_frame=raw_frame
    )
    if any(manifest[key] != prior[key] for key in ("train_sha256", "splits_sha256")):
        raise ValueError("分布距离实验的训练表或划分不一致")
    for arm in ("A0", "A2"):
        if not original[arm].equals(trials[arm]):
            raise ValueError(f"分布距离实验的 {arm} 对照未复现")
    reference = trials["A2"]
    positive = reference["label"].eq(1)
    baseline = reference["prediction"].eq(1)
    groups = report["groups"]
    paired = {
        name: joint_predictions(trials[name], groups[name]["limited"])
        for name in candidates
        if groups[name]["limited"]["feasible"]
    }
    b1_hit = paired["B1"]["prediction"].eq(1) if "B1" in paired else None
    result: dict[str, Any] = {
        "run_id": manifest["run_id"],
        "cohort_ids": reference.loc[hard, "row_id"].tolist(),
        "b1_scores_reproduced": original["B1"].equals(trials["B1"]),
        "b1_decisions_changed": int((b1_hit != prior_joint).sum()) if b1_hit is not None else None,
        "unavailable": [name for name in candidates if name not in paired],
        "outcomes": {},
    }
    # 先锁定历史子集，再按行号回看候选，绝不在本轮重新筛选困难样本。
    for name in candidates:
        table = trials[name]
        grid = trials[name]["prediction"].eq(1)
        decisions = {"grid": grid}
        if name in paired:
            limits = {
                i: item["threshold"] for i, item in enumerate(groups[name]["limited"]["folds"], 1)
            }
            decisions["limited"] = table["probability"].ge(table["fold"].map(limits))
            decisions["joint"] = paired[name]["prediction"].eq(1)
        for mode, hit in decisions.items():
            counts = error_counts(table.assign(prediction=hit.astype(int)))
            result["outcomes"][f"{name}_{mode}"] = {
                **counts,
                "within_limits": counts["fp"] <= groups["A2"]["fp"]
                and counts["fn"] <= groups["A2"]["fn"],
                "recovered_ids": table.loc[hard & hit, "row_id"].tolist(),
                "remaining_ids": table.loc[hard & ~hit, "row_id"].tolist(),
                "new_misses_vs_a2": int((positive & baseline & ~hit).sum()),
                "new_misses_vs_b1_joint": int((positive & b1_hit & ~hit).sum())
                if b1_hit is not None
                else None,
                "corrected_misses_vs_b1_joint": int((positive & ~b1_hit & hit).sum())
                if b1_hit is not None
                else None,
            }
    return result


def compare_misses(
    reference_run: Path,
    boost_run: Path,
    *,
    train_path: Path | None = None,
    test_path: Path | None = None,
    b2_run: Path | None = None,
    b3_run: Path | None = None,
    b4_run: Path | None = None,
    neighbors: bool = False,
) -> dict[str, Any]:
    if neighbors and train_path is None:
        raise ValueError("邻域诊断需要本地训练表")
    old, controls, _ = _read_predictions(reference_run.resolve(), ("A0", "A1", "A2", "A3"))
    new, trials, summary = _read_predictions(boost_run.resolve(), ("A0", "A2", "B0", "B1"))
    if any(old[key] != new[key] for key in ("train_sha256", "splits_sha256")):
        raise ValueError("两次实验训练表或划分不一致")
    keys = ["row_id", "fold", "label"]
    reference = controls["A2"]
    for table in (*controls.values(), *trials.values()):
        if not reference[keys].equals(table[keys]):
            raise ValueError("预测表的折号、行号或标签不一致")
    for arm in ("A0", "A2"):
        if not controls[arm].equals(trials[arm]):
            raise ValueError(f"对照 {arm} 的外层预测未复现")
    positive = reference["label"].eq(1)
    common = positive.copy()
    all_found = positive.copy()
    for table in controls.values():
        common &= table["prediction"].eq(0)
        all_found &= table["prediction"].eq(1)
    outcomes = {}
    for arm in ("B0", "B1"):
        trial = trials[arm]
        policies = {"grid": trial["prediction"].eq(1)}
        limited = summary["groups"][arm]["limited"]
        if limited["feasible"]:
            thresholds = {k: row["threshold"] for k, row in enumerate(limited["folds"], 1)}
            cutoffs = trial["fold"].map(thresholds)
            if not cutoffs.between(0, 1).all():
                raise ValueError("无效的限误报阈值")
            policies["limited"] = trial["probability"] >= cutoffs
        for rule, decision in policies.items():
            recovered = common & decision
            outcomes[f"{arm}_{rule}"] = {
                "recovered_ids": trial.loc[recovered, "row_id"].tolist(),
                "remaining": int((common & ~decision).sum()),
                "new_misses_vs_all": int((all_found & ~decision).sum()),
                "new_misses_vs_a2": int(
                    (positive & reference["prediction"].eq(1) & ~decision).sum()
                ),
                "corrected_misses_vs_a2": int(
                    (positive & reference["prediction"].eq(0) & decision).sum()
                ),
                "fp": int((~positive & decision).sum()),
                "fn": int((positive & ~decision).sum()),
            }
    result: dict[str, Any] = {
        "reference": old["run_id"],
        "trial": new["run_id"],
        "common_ids": reference.loc[common, "row_id"].tolist(),
        "outcomes": outcomes,
    }
    trial = trials["B1"]
    limited = summary["groups"]["B1"]["limited"]
    if not limited["feasible"]:
        if train_path is not None or any(run is not None for run in (b2_run, b3_run, b4_run)):
            raise ValueError("历史 B1 限误报阈值无解，无法定义困难子集或追加对照")
        result["joint"] = {"feasible": False}
        return result
    limits = trial["fold"].map({n: item["threshold"] for n, item in enumerate(limited["folds"], 1)})
    cutoff = pd.concat([trial["threshold"], limits], axis=1).max(axis=1)
    joint = trial["probability"].ge(cutoff)
    counts = error_counts(trial.assign(prediction=joint.astype(int)))
    ref = error_counts(reference)
    result["joint"] = {
        "feasible": True,
        "stage": "retrospective_oof",
        **counts,
        "within_limits": counts["fp"] <= ref["fp"] and counts["fn"] <= ref["fn"],
        "recovered_ids": trial.loc[common & joint, "row_id"].tolist(),
        "remaining_ids": trial.loc[common & ~joint, "row_id"].tolist(),
    }
    frame = None
    if train_path is not None:
        train_path = training_path(
            train_path, test_path or train_path.with_name("aps_failure_test_set.csv")
        )
        if digest_file(train_path) != new["train_sha256"]:
            raise ValueError("诊断用训练表与归档摘要不符")
        frame = load_aps_table(train_path)
        labels = binarize_target(frame.pop("class"))
        if digest_file(train_path) != new["train_sha256"] or not np.array_equal(
            labels, trial["label"]
        ):
            raise ValueError("训练文件变化或标签与归档不一致")
        result["shape_profile"] = _shape_profile(
            frame,
            labels,
            trial,
            common,
            trial["probability"].ge(limits),
            joint,
            cutoff,
            neighbors,
        )
    hard = common & trial["probability"].lt(limits)
    if b2_run is not None:
        result["b2"] = _compare_distance(b2_run, new, trials, joint, hard)
    if b3_run is not None:
        result["b3"] = _compare_distance(b3_run, new, trials, joint, hard, b3=True, raw_frame=frame)
    if b4_run is not None:
        result["b4"] = _compare_distance(b4_run, new, trials, joint, hard, b4=True, raw_frame=frame)
    return result
