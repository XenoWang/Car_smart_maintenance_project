"""分类基线的训练、原始特征推理产物与评估报告。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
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

from smart_maintenance.data.loaders import LOGISTICS_TARGET, VEHICLE_TARGET, load_dataset
from smart_maintenance.data.preprocessing import binarize_target
from smart_maintenance.evaluate.metrics import decision_threshold, find_cost_optimal_threshold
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


def check_aps_holdout(train: pd.DataFrame, test: pd.DataFrame) -> int:
    """按含标签的行摘要计重，拒绝整份测试表都能从训练记录中取出的划分。"""
    if test.empty or set(train.columns) != set(test.columns):
        raise ValueError("APS 测试表为空或与训练字段不一致")
    # 对齐列和数值类型，分别归一化标签以兼容两表使用不同的二元表示。
    combined = pd.concat([train, test], ignore_index=True)
    combined["class"] = np.concatenate(
        [binarize_target(train["class"]).to_numpy(), binarize_target(test["class"]).to_numpy()]
    )
    # pandas 按浮点位模式计算摘要，-0.0 与 0.0 的位模式不同。只改拼接表，不改原始数据。
    for column in combined.select_dtypes(include=np.floating).columns:
        values = combined[column]
        combined[column] = values.mask(values.eq(0).fillna(False), 0.0)
    hashes = pd.util.hash_pandas_object(combined, index=False).to_numpy()
    shared = Counter(hashes[: len(train)]) & Counter(hashes[len(train) :])
    overlap = sum(shared.values())
    if overlap == len(test):
        if len(train) == len(test):
            raise ValueError("APS 训练与测试表内容完全相同，请检查文件划分")
        raise ValueError("APS 测试表全部包含在训练记录中，请检查文件划分")
    return overlap


def _metrics_digest(metrics: dict[str, int]) -> str:
    payload = json.dumps(metrics, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def aps_threshold_grid(cfg: DictConfig) -> np.ndarray:
    """普通训练和特征对照共享同一计分契约与候选顺序。"""
    if (cfg.data.cost.fp, cfg.data.cost.fn) != (10, 500):
        raise ValueError("APS 官方成本固定为误报 10、漏报 500")
    grid = cfg.evaluate.threshold_grid
    start, stop = decision_threshold(grid.start), decision_threshold(grid.stop)
    if start >= stop or type(grid.count) is not int or grid.count < 2:
        raise ValueError("无效的 APS 阈值搜索范围或候选数")
    if type(cfg.evaluate.oof_folds) is not int or cfg.evaluate.oof_folds < 2:
        raise ValueError("APS 折数必须为不小于 2 的整数")
    return np.linspace(start, stop, grid.count)


def build_classifier(
    cfg: DictConfig, *, add_indicator: bool = False, histogram_groups: tuple[str, ...] = ()
) -> Pipeline:
    """每次创建独立森林，默认特征路径与普通分类基线相同。"""
    return Pipeline(
        [
            (
                "features",
                BaselineFeatures(
                    cfg.data.missing_threshold,
                    cfg.features.min_variance,
                    cfg.features.corr_threshold,
                    add_indicator=add_indicator,
                    histogram_groups=histogram_groups,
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


def run(cfg: DictConfig) -> dict[str, Any]:
    root = _experiment_dir(cfg)
    excluded = cfg.data.drop_columns
    if (
        not isinstance(excluded, Sequence)
        or isinstance(excluded, (str, bytes))
        or any(not isinstance(name, str) or not name or name.strip() != name for name in excluded)
    ):
        raise ValueError("drop_columns 必须是非空字段名组成的列表，可用空列表表示不排除")
    if not isinstance(cfg.experiment.mlflow_enabled, bool):
        raise ValueError("mlflow_enabled 必须为布尔值")
    if cfg.experiment.resume:
        raise ValueError("分类基线只允许从零训练。请使用 experiment.resume=false。")
    aps = cfg.data.name == "scania_aps"
    if aps and Path(cfg.data.train_path).resolve() == Path(cfg.data.test_path).resolve():
        raise ValueError("APS 官方训练文件和测试文件必须不同")
    if aps:
        grid = aps_threshold_grid(cfg)
    else:
        threshold = decision_threshold(cfg.evaluate.threshold)

    train, official_test = load_dataset(cfg)
    target = cfg.data.target
    overlap = None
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
        overlap = check_aps_holdout(train, official_test)
        test = official_test
        split = "official_aps_test"
    dropped = [target, *excluded]
    # 使用重新命名的标签时，源数据里可能同时留有原标签。
    original = {"vehicle_maintenance": VEHICLE_TARGET, "logistics": LOGISTICS_TARGET}.get(
        cfg.data.name
    )
    if original and original in train and original not in dropped:
        dropped.append(original)
    X_train = train.drop(columns=dropped, errors="ignore")
    y_train = binarize_target(train[target])
    if set(y_train.unique()) != {0, 1}:
        raise ValueError("二分类训练集必须同时包含正类与负类")
    if aps and y_train.value_counts().min() < cfg.evaluate.oof_folds:
        raise ValueError("APS 每类训练样本数不能少于折数")
    estimator = build_classifier(cfg)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    directory = root / run_id
    with start_run(
        cfg.experiment.name, cfg.experiment.mlflow_tracking_uri, cfg.experiment.mlflow_enabled
    ):
        if aps:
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
                thresholds=grid,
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
            "excluded_columns": dropped,
            "aps_shared_records": overlap,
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


def read_report(cfg: DictConfig) -> dict[str, Any]:
    """读取指定数据集、实验最近一次完整写出的分类报告。"""
    reports = sorted(
        path
        for path in _experiment_dir(cfg).glob("*/metrics.json")
        if path.is_file() and (path.parent / "manifest.json").is_file()
    )
    if not reports:
        raise FileNotFoundError("该数据集与实验尚无新格式的分类报告")
    path = reports[-1]
    manifest = load_json(path.parent / "manifest.json")
    if not isinstance(manifest, dict):
        raise ValueError("分类报告的运行清单无效")
    config = manifest.get("config")
    model_config = config.get("model") if isinstance(config, dict) else None
    expected = {
        "run_id": path.parent.name,
        "dataset": cfg.data.name,
        "experiment": cfg.experiment.name,
        "target": cfg.data.target,
        "split": "official_aps_test" if cfg.data.name == "scania_aps" else "internal_stratified_holdout",
    }
    if (
        not isinstance(model_config, dict)
        or model_config.get("name") != cfg.model.name
        or any(manifest.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("分类报告与运行目录、数据集或实验配置不匹配")
    threshold = decision_threshold(manifest.get("threshold"))
    metrics = load_json(path)
    counts = {"n_false_positives", "n_false_negatives"}
    keys = counts | {"total_cost"} if cfg.data.name == "scania_aps" else counts
    if not isinstance(metrics, dict) or set(metrics) != keys or any(
        type(metrics[key]) is not int or metrics[key] < 0 for key in counts
    ):
        raise ValueError("分类指标字段或错误计数不合法")
    fp, fn = metrics["n_false_positives"], metrics["n_false_negatives"]
    if "test_rows" in manifest:
        count = manifest["test_rows"]
        if type(count) is not int or count < 1 or fp + fn > count:
            raise ValueError("测试行数无效或分类错误数超过测试行数")
    if "total_cost" in metrics:
        # 早期配置可将 10、500 写成浮点数，允许数值相等的历史总分。
        total = metrics["total_cost"]
        if (
            isinstance(total, bool)
            or not isinstance(total, (int, float))
            or total != 10 * fp + 500 * fn
        ):
            raise ValueError("APS 总分与误报、漏报不一致")
    if "metrics_sha256" in manifest and manifest["metrics_sha256"] != _metrics_digest(metrics):
        raise ValueError("指标文件与运行清单的摘要不匹配")
    return {
        **expected,
        "model": cfg.model.name,
        "threshold": threshold,
        "metrics": metrics,
        "metrics_digest_verified": "metrics_sha256" in manifest,
    }


def evaluate(cfg: DictConfig) -> None:
    """保留程序调用时的结构化报告日志。"""
    report = read_report(cfg)
    if not report["metrics_digest_verified"]:
        log.warning("legacy_report_without_metrics_digest", run_id=report["run_id"])
    log.info("classification_report", **report)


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
