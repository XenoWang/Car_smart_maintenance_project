"""B1 与 A2 的独立复评入口。只有模型和阈值全部冻结后才能读取评估表。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from smart_maintenance.evaluate.metrics import maintenance_cost
from smart_maintenance.experiments.aps_ablation import (
    _fit,
    _fold_ids,
    _plan,
    _predictions,
    _read_samples,
)
from smart_maintenance.experiments.aps_budget import choose_budget_threshold
from smart_maintenance.experiments.aps_diagnostics import _read_predictions
from smart_maintenance.experiments.aps_report import scores
from smart_maintenance.experiments.aps_store import (
    digest_file,
    digest_object,
    exclusive_run,
    new_directory,
    save_table,
    seal,
)
from smart_maintenance.models.baseline import ClassificationBaseline
from smart_maintenance.pipeline import check_aps_holdout
from smart_maintenance.utils.io import load_artifact, save_artifact, save_json


def _freeze_pair(
    cfg: DictConfig, frame: pd.DataFrame, labels: pd.Series, output: Path
) -> tuple[dict[str, ClassificationBaseline], dict[str, Any]]:
    inner = _fold_ids(labels, cfg.evaluate.oof_folds, cfg.seed)
    models: dict[str, ClassificationBaseline] = {}
    info: dict[str, dict[str, Any]] = {}
    oof: dict[str, pd.DataFrame] = {}
    for name in ("A2", "B1"):
        models[name], info[name] = _fit(cfg, name, frame, labels, inner, output / name)
        table = pd.read_csv(output / name / "inner_oof.csv", float_precision="round_trip")
        if not (
            np.array_equal(table["row_id"], labels.index)
            and np.array_equal(table["label"], labels)
            and np.array_equal(table["inner_fold"], inner)
        ):
            raise ValueError("全量重训的折外记录与训练样本不匹配")
        oof[name] = table
    budget = choose_budget_threshold(oof["A2"], oof["B1"], models["A2"].threshold)
    if budget["threshold"] is None:
        raise ValueError("A2 误报预算内无可行阈值，停止复评")
    candidate = models["B1"]
    grid = candidate.threshold
    candidate.threshold = max(grid, budget["threshold"])
    joint_cost, fp, fn = maintenance_cost(
        labels, (oof["B1"]["probability"] >= candidate.threshold).astype(int)
    )
    info["B1"].update(
        grid_threshold=grid,
        grid_cost=info["B1"]["inner_cost"],
        threshold=candidate.threshold,
        inner_cost=joint_cost,
        inner_fp=fp,
        inner_fn=fn,
        budget=budget,
    )
    # _fit 已核对原网格模型。这里必须再次核对真正用于评估的共同报警阈值。
    path = output / "B1/model.joblib"
    save_artifact(candidate, path)
    restored = load_artifact(path)
    probe = frame.loc[labels.groupby(labels, sort=False).head(32).index]
    if not (
        isinstance(restored, ClassificationBaseline)
        and restored.threshold == candidate.threshold
        and restored.predict_proba(probe).equals(candidate.predict_proba(probe))
        and restored.predict(probe).equals(candidate.predict(probe))
    ):
        raise ValueError("共同报警模型往返核验失败")
    models["B1"] = restored
    info["B1"]["model_bytes"] = path.stat().st_size
    for name in models:
        save_json(info[name], output / name / "fit.json")
    return models, {"grid": grid, "budget": budget, "joint": restored.threshold}


def joint_review(cfg: DictConfig, reference: Path) -> Path:
    """专用于事先确定的 A2 和 B1 共同报警规则，不自动挑选或发布模型。"""
    if not cfg.ablation.boost or cfg.ablation.include_a3:
        raise ValueError("共同报警复评需要提升树协议")
    root = Path(cfg.ablation.output_dir).resolve()
    run = reference.resolve(strict=True)
    if run.parent != root or not run.is_dir():
        raise ValueError("请提供本项目的提升树对照目录")
    with exclusive_run(run, read_only=True):
        prior, _, _ = _read_predictions(run, ("A0", "A2", "B0", "B1"))
        frame, labels, _, metadata = _plan(cfg)
        for key in ("config", "train_sha256", "splits_sha256", "seed", "versions"):
            if digest_object(prior[key]) != digest_object(metadata[key]):
                raise ValueError(f"复评与原对照的 {key} 不一致")
        output = new_directory(root / "joint_review")
        models, rule = _freeze_pair(cfg, frame, labels, output)
        files = tuple(
            f"{name}/{filename}"
            for name in models
            for filename in ("model.joblib", "fit.json", "inner_oof.csv")
        )
        fingerprints = {name: digest_file(output / name) for name in files}
        frozen = {
            "run_id": output.name,
            "reference": run.name,
            "reference_manifest": digest_object(prior),
            "training": metadata,
            "candidate": "B1",
            "baseline": "A2",
            "rule": rule,
            "thresholds": {name: model.threshold for name, model in models.items()},
            "files": fingerprints,
        }
        save_json(frozen, output / "frozen.json")
        frozen_hash = digest_file(output / "frozen.json")
        test_path = Path(cfg.data.test_path).resolve(strict=True)
        if test_path.samefile(cfg.data.train_path):
            raise ValueError("官方测试文件不得与训练文件相同")
        fingerprint = digest_file(test_path)
        test, truth = _read_samples(
            test_path, cfg.ablation.expected_test_rows, cfg.ablation.expected_features
        )
        if set(frame.columns) != set(test.columns) or digest_file(test_path) != fingerprint:
            raise ValueError("官方表字段不一致或读取期间已变化")
        overlap = check_aps_holdout(
            frame.assign(**{"class": labels}), test.assign(**{"class": truth})
        )
        results = {}
        for name, model in models.items():
            table = _predictions(model, test, truth, 0)
            save_table(table, output / name / "predictions.csv")
            results[name] = scores(table, cfg.ablation.high_missing_fraction)
        if digest_file(output / "frozen.json") != frozen_hash or any(
            digest_file(output / filename) != digest for filename, digest in fingerprints.items()
        ):
            raise ValueError("复评期间冻结材料有变化")
        delta = {key: results["B1"][key] - results["A2"][key] for key in ("fp", "fn", "cost")}
        save_json(
            {
                "run_id": output.name,
                "stage": "joint_official_reassessment",
                "public_test_previously_explored": True,
                "test_sha256": fingerprint,
                "aps_shared_records": overlap,
                "results": results,
                "delta": delta,
                "within_limits": delta["fp"] <= 0 and delta["fn"] <= 0,
            },
            output / "official.json",
        )
        seal(
            output,
            frozen_hash,
            (*files, "frozen.json", "official.json", "A2/predictions.csv", "B1/predictions.csv"),
        )
        return output
