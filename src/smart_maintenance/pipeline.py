"""分类基线的训练、原始特征推理产物与评估报告。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from smart_maintenance.data.loaders import load_dataset
from smart_maintenance.data.preprocessing import binarize_target
from smart_maintenance.evaluate.metrics import find_cost_optimal_threshold
from smart_maintenance.models.baseline import BaselineFeatures, ClassificationBaseline
from smart_maintenance.recommend.policy import (
    DEFAULT_SCHEDULES,
    PolicyConfig,
    build_recommendation_table,
)
from smart_maintenance.utils.io import atomic_output, load_json, save_artifact, save_json
from smart_maintenance.utils.logging import get_logger
from smart_maintenance.utils.mlflow import log_metrics, log_params, start_run

log = get_logger(__name__)


def _policy_from_cfg(cfg: DictConfig) -> PolicyConfig:
    if len(cfg.policy.clamp) != 2:
        raise ValueError("周期系数区间必须给出上下限")
    return PolicyConfig(
        clamp=(cfg.policy.clamp[0], cfg.policy.clamp[1]),
        population_mean_score=cfg.policy.population_mean_score,
    )


def _experiment_dir(cfg: DictConfig) -> Path:
    if cfg.model.name != "module_weights":
        raise ValueError("分类基线仅支持 module_weights 随机森林")
    if cfg.data.name == "scania_aps" and cfg.data.target != "class":
        raise ValueError("APS 官方计分仅适用于 class 标签")
    root = Path(cfg.paths.classification_dir)
    for name in (cfg.data.name, cfg.experiment.name):
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or Path(name).name != name
            or "/" in name
            or "\\" in name
        ):
            raise ValueError(f"无效的实验目录名称: {name!r}")
        root = root / name
    return root


def _data_digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256(frame.dtypes.to_string().encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _same_aps_records(train: pd.DataFrame, test: pd.DataFrame) -> bool:
    """仅拒绝全表重复。保留重复行的出现次数，不要求行、列顺序相同。"""
    if len(train) != len(test):
        return False
    # 统一列顺序和数值类型，避免同一列在两份 CSV 中分别被推断为整数和浮点。
    combined = pd.concat([train, test], ignore_index=True)
    combined["class"] = binarize_target(combined["class"])
    hashes = pd.util.hash_pandas_object(combined, index=False).to_numpy()
    return np.array_equal(np.sort(hashes[: len(train)]), np.sort(hashes[len(train) :]))


def _metrics_digest(metrics: dict[str, int]) -> str:
    payload = json.dumps(metrics, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run(cfg: DictConfig) -> dict[str, Any]:
    root = _experiment_dir(cfg)
    if cfg.experiment.resume:
        raise ValueError("分类基线只允许从零训练。请使用 experiment.resume=false。")
    aps = cfg.data.name == "scania_aps"
    if aps and (cfg.data.cost.fp, cfg.data.cost.fn) != (10, 500):
        raise ValueError("APS 官方成本固定为误报 10、漏报 500")
    if aps and Path(cfg.data.train_path).resolve() == Path(cfg.data.test_path).resolve():
        raise ValueError("APS 官方训练文件和测试文件必须不同")

    train, official_test = load_dataset(cfg)
    target = cfg.data.target
    if official_test is None:
        train, test = train_test_split(
            train,
            stratify=binarize_target(train[target]),
            random_state=cfg.seed,
            test_size=cfg.model.split.test_size,
        )
        split = "internal_stratified_holdout"
        if binarize_target(test[target]).nunique() != 2:
            raise ValueError("分层留出集缺少一个类别，请检查样本数和划分比例")
    else:
        if _same_aps_records(train, official_test):
            raise ValueError("APS 训练与测试表内容完全相同，请检查文件划分")
        test = official_test
        split = "official_aps_test"
    dropped = [target, *cfg.data.drop_columns]
    X_train = train.drop(columns=dropped, errors="ignore")
    y_train = binarize_target(train[target])
    if set(y_train.unique()) != {0, 1}:
        raise ValueError("二分类训练集必须同时包含正类与负类")
    if aps and y_train.value_counts().min() < cfg.evaluate.oof_folds:
        raise ValueError("APS 每类训练样本数不能少于折数")
    estimator = Pipeline(
        [
            (
                "features",
                BaselineFeatures(
                    cfg.data.missing_threshold,
                    cfg.features.min_variance,
                    cfg.features.corr_threshold,
                ),
            ),
            (
                "forest",
                RandomForestClassifier(
                    n_estimators=cfg.model.n_estimators,
                    max_depth=cfg.model.max_depth,
                    class_weight=cfg.model.class_weight,
                    random_state=cfg.model.random_state,
                    n_jobs=cfg.model.n_jobs,
                ),
            ),
        ]
    )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    directory = root / run_id
    with start_run(
        cfg.experiment.name, cfg.experiment.mlflow_tracking_uri, cfg.experiment.mlflow_enabled
    ):
        threshold = float(cfg.evaluate.threshold)
        if not 0 <= threshold <= 1:
            raise ValueError("分类阈值必须位于 [0, 1]")
        if aps:
            grid = cfg.evaluate.threshold_grid
            if not (0 <= grid.start < grid.stop <= 1 and grid.count >= 2):
                raise ValueError("无效的 APS 阈值搜索范围或候选数")
            folds = StratifiedKFold(
                n_splits=cfg.evaluate.oof_folds, shuffle=True, random_state=cfg.seed
            )
            oof = cross_val_predict(estimator, X_train, y_train, cv=folds, method="predict_proba")[
                :, 1
            ]
            threshold, _ = find_cost_optimal_threshold(
                y_train,
                oof,
                cfg.data.cost.fp,
                cfg.data.cost.fn,
                thresholds=np.linspace(grid.start, grid.stop, grid.count),
            )
        estimator.fit(X_train, y_train)
        model = ClassificationBaseline(estimator, threshold)

        y_test = binarize_target(test[target])
        predicted = model.predict(test.drop(columns=dropped, errors="ignore"))
        fp = int(((y_test == 0) & (predicted == 1)).sum())
        fn = int(((y_test == 1) & (predicted == 0)).sum())
        metrics = {"n_false_positives": fp, "n_false_negatives": fn}
        if aps:
            metrics["total_cost"] = int(fp * cfg.data.cost.fp + fn * cfg.data.cost.fn)
        features = estimator.named_steps["features"]
        manifest = {
            "run_id": run_id,
            "dataset": cfg.data.name,
            "target": target,
            "split": split,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_sha256": _data_digest(train),
            "test_sha256": _data_digest(test),
            "metrics_sha256": _metrics_digest(metrics),
            "threshold": threshold,
            "threshold_source": "train_oof_grid" if aps else "fixed",
            "cost": {"fp": cfg.data.cost.fp, "fn": cfg.data.cost.fn, "unit": "APS challenge points"}
            if aps
            else None,
            "required_raw_columns": features.input_columns_.tolist(),
            "selected_features": features.selected_columns_,
            "versions": {
                k: version(k) for k in ("smart-maintenance", "scikit-learn", "pandas", "numpy")
            },
            "config": {
                key: OmegaConf.to_container(cfg[key], resolve=True)
                for key in ("data", "model", "features", "evaluate")
            },
            "seed": cfg.seed,
            "experiment": cfg.experiment.name,
        }
        directory.mkdir(parents=True, exist_ok=False)
        save_artifact(model, directory / "model.joblib")
        save_json(manifest, directory / "manifest.json")
        # 最后原子发布指标，供 evaluate 识别完整报告。
        save_json(metrics, directory / "metrics.json")
        log_params(
            {"run_id": run_id, "data": cfg.data.name, "split": split, "threshold": threshold}
        )
        log_metrics(metrics)
    log.info("classification_baseline_saved", directory=str(directory), **metrics)
    return metrics


def evaluate(cfg: DictConfig) -> None:
    """读取指定数据集、实验最近一次完整写出的分类报告。"""
    reports = sorted(_experiment_dir(cfg).glob("*/metrics.json"))
    if not reports:
        raise FileNotFoundError("该数据集与实验尚无新格式的分类报告")
    path = reports[-1]
    manifest = load_json(path.parent / "manifest.json")
    expected = {
        "run_id": path.parent.name,
        "dataset": cfg.data.name,
        "experiment": cfg.experiment.name,
        "target": cfg.data.target,
        "split": "official_aps_test" if cfg.data.name == "scania_aps" else "internal_stratified_holdout",
    }
    if (
        not isinstance(manifest, dict)
        or any(manifest.get(key) != value for key, value in expected.items())
        or manifest.get("config", {}).get("model", {}).get("name") != cfg.model.name
    ):
        raise ValueError("分类报告与运行目录、数据集或实验配置不匹配")
    threshold = manifest.get("threshold")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("分类报告的阈值必须在 [0, 1] 内")
    metrics = load_json(path)
    keys = {"n_false_positives", "n_false_negatives"}
    if cfg.data.name == "scania_aps":
        keys.add("total_cost")
    if not isinstance(metrics, dict) or set(metrics) != keys or any(
        type(value) is not int or value < 0 for value in metrics.values()
    ):
        raise ValueError("分类指标字段或错误计数不合法")
    fp, fn = metrics["n_false_positives"], metrics["n_false_negatives"]
    if "test_rows" in manifest:
        count = manifest["test_rows"]
        if type(count) is not int or count < 1 or fp + fn > count:
            raise ValueError("测试行数无效或分类错误数超过测试行数")
    if "total_cost" in metrics and metrics["total_cost"] != 10 * fp + 500 * fn:
        raise ValueError("APS 总分与误报、漏报不一致")
    if "metrics_sha256" in manifest:
        if manifest["metrics_sha256"] != _metrics_digest(metrics):
            raise ValueError("指标文件与运行清单的摘要不匹配")
    else:
        log.warning("legacy_report_without_metrics_digest", run_id=path.parent.name)
    log.info(
        "classification_report",
        **expected,
        model=cfg.model.name,
        threshold=threshold,
        metrics=metrics,
    )


def recommend(cfg: DictConfig) -> None:
    """按驾驶评分档位生成个性化周期对照表并落盘."""
    artifacts = Path(cfg.paths.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    rec_table = build_recommendation_table(
        DEFAULT_SCHEDULES, list(cfg.policy.demo_scores), _policy_from_cfg(cfg)
    )
    out = artifacts / "recommendations_demo.csv"
    with atomic_output(out) as temporary:
        rec_table.to_csv(temporary, index=False)
    log.info("recommendation_table_saved", path=str(out), rows=len(rec_table))
