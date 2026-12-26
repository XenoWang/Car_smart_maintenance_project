"""在两次运行完成后回看共同漏报，不让历史错例进入拟合或选阈值。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smart_maintenance.experiments.aps_store import (
    FOLD_FILES,
    REPORT_FILES,
    digest_file,
    digest_object,
    verify,
)
from smart_maintenance.utils.io import load_json


def _read_predictions(
    directory: Path, arms: tuple[str, ...]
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
    opts = manifest["config"]["ablation"]
    tables = {}
    for arm in arms:
        folds = []
        for fold in range(1, opts["outer_folds"] + 1):
            source = directory / arm / f"fold-{fold:02d}"
            verify(source, key, FOLD_FILES)
            rows = pd.read_csv(source / "predictions.csv", float_precision="round_trip")
            if not rows["fold"].eq(fold).all():
                raise ValueError("预测表与外层折号不符")
            folds.append(rows)
        table = pd.concat(folds, ignore_index=True).sort_values("row_id").reset_index(drop=True)
        if not np.array_equal(table["row_id"], np.arange(opts["expected_train_rows"])):
            raise ValueError("预测表行号缺失或重复")
        tables[arm] = table
    return manifest, tables, summary


def compare_misses(reference_run: Path, boost_run: Path) -> dict[str, Any]:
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
    return {
        "reference": old["run_id"],
        "trial": new["run_id"],
        "common_ids": reference.loc[common, "row_id"].tolist(),
        "outcomes": outcomes,
    }
