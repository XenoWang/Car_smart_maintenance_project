"""端到端流水线编排: 加载 → 清洗 → 训练 → 评估 → 推荐 → 产物落盘."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pandas as pd
from omegaconf import DictConfig
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from smart_maintenance.data.features import select_features
from smart_maintenance.data.loaders import load_dataset
from smart_maintenance.data.preprocessing import prepare_binary_dataset
from smart_maintenance.evaluate.backtest import run_backtest
from smart_maintenance.evaluate.metrics import (
    classification_summary,
    expected_calibration_error,
    find_cost_optimal_threshold,
    maintenance_cost,
)
from smart_maintenance.models.module_weights import ModuleWeightModel
from smart_maintenance.recommend.policy import (
    DEFAULT_SCHEDULES,
    PolicyConfig,
    build_recommendation_table,
)
from smart_maintenance.utils.io import load_json, save_artifact, save_json
from smart_maintenance.utils.logging import get_logger
from smart_maintenance.utils.mlflow import log_metrics, log_params, start_run

log = get_logger(__name__)

# 演示用驾驶评分档位: 激进 / 平均 / 温和
DEMO_SCORES = [0.2, 0.5, 0.8]


def _build_model(cfg: DictConfig) -> ModuleWeightModel:
    """按配置构建模型 (当前已接入 module_weights, 其余模型见路线图)."""
    name = cfg.model.name
    if name == "module_weights":
        return ModuleWeightModel(
            n_estimators=cfg.model.n_estimators,
            max_depth=cfg.model.max_depth,
            class_weight=cfg.model.class_weight,
            random_state=cfg.model.random_state,
        )
    raise NotImplementedError(f"未接入流水线的模型: {name} (已接入: module_weights)")


def _policy_from_cfg(cfg: DictConfig) -> PolicyConfig:
    return PolicyConfig(
        clamp=(cfg.policy.clamp[0], cfg.policy.clamp[1]),
        population_mean_score=cfg.policy.population_mean_score,
    )


def _tune_threshold(
    model: ModuleWeightModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cost_fp: float,
    cost_fn: float,
    seed: int,
) -> float:
    """在训练集 3 折 OOF 概率上搜索成本最优阈值 (测试集不参与调参)."""
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    oof = cross_val_predict(model.model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, _ = find_cost_optimal_threshold(y_train, oof, cost_fp, cost_fn)
    return threshold


def run(cfg: DictConfig) -> dict[str, Any]:
    """执行完整训练流水线, 返回指标摘要."""
    log.info(
        "pipeline_start", data=cfg.data.name, model=cfg.model.name, experiment=cfg.experiment.name
    )
    artifacts = Path(cfg.paths.artifacts_dir)

    # 1. 数据加载与清洗
    df, target = load_dataset(cfg)
    X, y = prepare_binary_dataset(
        df,
        target=target,
        drop_columns=list(cfg.data.get("drop_columns", [])),
        missing_threshold=cfg.data.missing_threshold,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.model.get("split", {"test_size": 0.2}).test_size,
        random_state=cfg.seed,
        stratify=y,
    )
    log.info(
        "data_ready",
        n_samples=len(X),
        n_features=X.shape[1],
        n_train=len(X_train),
        n_test=len(X_test),
    )

    # 1.5 特征选择: 依据仅来自训练集 (近零方差 + 高相关冗余), 同步应用到测试集
    X_train, X_test, _ = select_features(
        X_train,
        y_train,
        X_test,
        corr_threshold=cfg.features.corr_threshold,
        min_variance=cfg.features.min_variance,
    )
    log.info("feature_selection", n_features_selected=X_train.shape[1])

    # 2. 训练与评估 (MLflow 追踪); 已存在模型时加载并增强训练
    model_path = artifacts / "model.joblib"
    with start_run(
        cfg.experiment.name, cfg.experiment.mlflow_tracking_uri, cfg.experiment.mlflow_enabled
    ):
        if cfg.experiment.resume and model_path.exists():
            model = cast(ModuleWeightModel, ModuleWeightModel.load(model_path))
            n_before = model.n_estimators_trained
            if n_before >= cfg.model.max_estimators:
                log.info(
                    "incremental_skip", reason="已达树数量上限", n_estimators=n_before
                )
            else:
                model.incremental_fit(X_train, y_train, n_estimators_add=cfg.model.n_estimators)
                log.info(
                    "incremental_train",
                    added=model.n_estimators_trained - n_before,
                    total=model.n_estimators_trained,
                )
        else:
            model = _build_model(cfg)
            model.fit(X_train, y_train)
            log.info("full_train", n_estimators=model.n_estimators_trained)
        y_score = model.predict_proba(X_test).iloc[:, 1]

        # 决策阈值: 训练集 CV 上按成本矩阵调优 (漏检 500 vs 误检 10)
        if cfg.evaluate.tune_threshold:
            model.threshold = _tune_threshold(
                model, X_train, y_train, cfg.evaluate.cost_fp, cfg.evaluate.cost_fn, cfg.seed
            )
            log.info("threshold_tuned", threshold=round(model.threshold, 4))
        y_pred = (y_score.to_numpy() >= model.threshold).astype(int)

        summary = classification_summary(y_test, y_pred, y_score)
        total_cost, n_fp, n_fn = maintenance_cost(
            y_test, y_pred, cfg.evaluate.cost_fp, cfg.evaluate.cost_fn
        )
        summary.update(
            {
                "total_cost": total_cost,
                "n_false_positives": n_fp,
                "n_false_negatives": n_fn,
                "ece": expected_calibration_error(y_test, y_score),
                "threshold": model.threshold,
            }
        )
        log_params(
            {
                "data": cfg.data.name,
                "model": cfg.model.name,
                "n_estimators": cfg.model.n_estimators,
                "max_depth": cfg.model.max_depth,
            }
        )
        log_metrics(summary)
        save_artifact(model, artifacts / "model.joblib")
        save_json(summary, artifacts / "metrics.json")
    log.info("pipeline_done", metrics=summary)

    # 3. 推荐策略演示: 不同驾驶评分档位的分模块周期表
    rec_table = build_recommendation_table(DEFAULT_SCHEDULES, DEMO_SCORES, _policy_from_cfg(cfg))
    rec_table.to_csv(artifacts / "recommendations_demo.csv", index=False)
    log.info("recommendation_table_saved", path=str(artifacts / "recommendations_demo.csv"))
    return summary


def evaluate(cfg: DictConfig) -> None:
    """查看已保存指标, 并用合成历史事件演示成本回测.

    TODO: 接入真实保养历史 (logistics 的 Maintenance_History / 时间线) 后替换演示数据.
    """
    artifacts = Path(cfg.paths.artifacts_dir)
    metrics_path = artifacts / "metrics.json"
    if metrics_path.exists():
        log.info("saved_metrics", metrics=load_json(metrics_path))
    else:
        log.warning("no_artifacts", path=str(metrics_path), hint="先运行 smart-maintenance train")

    # 演示回测: 三辆车 × 8 模块的合成历史, 对比基准周期策略与个性化策略
    demo_history = pd.DataFrame(
        {
            "vehicle_id": [f"v{i}" for i in range(3) for _ in DEFAULT_SCHEDULES],
            "module": [s.module for _ in range(3) for s in DEFAULT_SCHEDULES],
            "date": pd.to_datetime("2026-01-01")
            + pd.to_timedelta([60 * i for i in range(3 * len(DEFAULT_SCHEDULES))], unit="D"),
            "odometer": [8000.0 * (j + 1) for i in range(3) for j in range(len(DEFAULT_SCHEDULES))],
            "is_breakdown": [
                1 if (i + j) % 7 == 0 else 0
                for i in range(3)
                for j in range(len(DEFAULT_SCHEDULES))
            ],
        }
    )
    scores = pd.Series({"v0": 0.2, "v1": 0.5, "v2": 0.8})
    result = run_backtest(demo_history, DEFAULT_SCHEDULES, scores, _policy_from_cfg(cfg))
    log.info("backtest_demo", **result.to_dict())


def recommend(cfg: DictConfig) -> None:
    """按驾驶评分档位生成个性化周期对照表并落盘."""
    artifacts = Path(cfg.paths.artifacts_dir)
    rec_table = build_recommendation_table(DEFAULT_SCHEDULES, DEMO_SCORES, _policy_from_cfg(cfg))
    out = artifacts / "recommendations_demo.csv"
    rec_table.to_csv(out, index=False)
    log.info("recommendation_table_saved", path=str(out), rows=len(rec_table))
