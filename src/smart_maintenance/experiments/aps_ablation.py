"""APS 单变量特征实验。比较阶段的所有划分只来自训练文件。"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf, open_dict
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from smart_maintenance.config import load_config
from smart_maintenance.data.aps_features import HISTOGRAM_GROUPS, histogram_features
from smart_maintenance.data.loaders import load_aps_table
from smart_maintenance.data.preprocessing import binarize_target
from smart_maintenance.evaluate.metrics import find_cost_optimal_threshold
from smart_maintenance.experiments.aps_density import DENSITY_COLUMNS, DensityFeatures
from smart_maintenance.experiments.aps_distance import (
    B3_COLUMNS,
    DISTANCE_COLUMNS,
    STRATIFY_COLUMN,
    DistanceFeatures,
)
from smart_maintenance.experiments.aps_report import (
    BOOST_ARMS,
    NATIVE_ARMS,
    FoldRecords,
    scores,
    summarize,
    variants_for,
    write_report,
)
from smart_maintenance.experiments.aps_store import (
    REPORT_FILES,
    boost_parameters,
    density_contract,
    digest_file,
    distance_contract,
    exclusive_run,
    forest_parameters,
    identity,
    new_directory,
    open_run,
    read_fold,
    save_table,
    seal,
    training_path,
    verify,
)
from smart_maintenance.models.baseline import BaselineFeatures, ClassificationBaseline
from smart_maintenance.pipeline import aps_threshold_grid, build_classifier, check_aps_holdout
from smart_maintenance.utils.io import load_artifact, load_json, save_artifact, save_json


def load_experiment_config(root: Path) -> DictConfig:
    """从仓库读取实验附加设置，普通训练入口不加载这份文件。"""
    cfg = load_config(["data=scania_aps", "model=module_weights"])
    options = OmegaConf.load(root / "configs/experiments/aps_feature_ablation.yaml")
    with open_dict(cfg):
        cfg.ablation = options
    cfg.paths.data_dir = str(root / cfg.paths.data_dir)
    cfg.ablation.output_dir = str(root / cfg.ablation.output_dir)
    return cfg


def _validate_config(cfg: DictConfig) -> None:
    if (cfg.data.name, cfg.data.target, cfg.model.name) != (
        "scania_aps",
        "class",
        "module_weights",
    ):
        raise ValueError("只能以现有 APS 分类器和 class 标签建立对照")
    if cfg.experiment.resume or cfg.data.drop_columns:
        raise ValueError("实验必须使用原始传感器表，从零拟合森林")
    aps_threshold_grid(cfg)
    opt = cfg.ablation
    variants_for(opt)
    if opt.boost:
        import xgboost

        if opt.boost_device not in ("cpu", "cuda") or cfg.model.class_weight != "balanced":
            raise ValueError("提升树对照要求有效设备及平衡类别权重")
        if opt.boost_device == "cuda" and not xgboost.build_info().get("USE_CUDA"):
            raise RuntimeError("当前 XGBoost 未编译 CUDA 支持")
        if type(opt.boost_depth) is not int or opt.boost_depth <= 0:
            raise ValueError("提升树深度必须为正整数")
        if (
            type(opt.boost_learning_rate) not in (float, int)
            or not 0 < opt.boost_learning_rate <= 1
        ):
            raise ValueError("提升树学习率必须在 (0, 1] 内")
    for key in (
        "outer_folds",
        "min_winning_folds",
        "bootstrap_samples",
        "expected_train_rows",
        "expected_train_positives",
        "expected_features",
        "expected_test_rows",
    ):
        if type(opt[key]) is not int or opt[key] < 1:
            raise ValueError(f"实验参数 {key} 必须为正整数")
    if opt.outer_folds < 2 or opt.min_winning_folds > opt.outer_folds:
        raise ValueError("外层折数或最低改善折数不合法")
    if any(
        type(value) not in (int, float) or not 0 <= value <= 1
        for value in (
            opt.high_missing_fraction,
            cfg.data.missing_threshold,
            cfg.features.corr_threshold,
        )
    ):
        raise ValueError("缺失比例和相关性阈值须在 0 到 1 之间")
    if type(opt.confidence) not in (int, float) or not 0 < opt.confidence < 1:
        raise ValueError("区间置信水平必须在 0 与 1 之间")
    variance = cfg.features.min_variance
    if type(variance) not in (int, float) or not np.isfinite(variance) or variance < 0:
        raise ValueError("最小方差必须为非负有限数")
    if tuple(opt.histogram_groups) != HISTOGRAM_GROUPS:
        raise ValueError("必须使用已确认的七组 APS 直方图")
    for seed in (cfg.seed, cfg.model.random_state):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("实验必须指定 32 位无符号整数随机种子")
    model = cfg.model
    if type(model.n_estimators) is not int or model.n_estimators < 1:
        raise ValueError("每次拟合的树数必须为正整数")
    if type(model.n_jobs) is not int or not model.n_jobs:
        raise ValueError("并行度必须为非零整数")
    if model.max_depth is not None and (type(model.max_depth) is not int or model.max_depth < 1):
        raise ValueError("森林深度必须为正整数或留空")


def _read_samples(path: Path, rows: int, width: int) -> tuple[pd.DataFrame, pd.Series]:
    frame = load_aps_table(path)
    if frame.shape != (rows, width + 1):
        raise ValueError(f"APS 数据规模不匹配，应有 {rows} 行、{width} 个原始特征")
    labels = binarize_target(frame.pop("class"))
    if set(labels.unique()) != {0, 1}:
        raise ValueError("实验数据必须同时包含正负样本")
    if not frame.columns.is_unique or len(frame.select_dtypes(include="number").columns) != width:
        raise ValueError("APS 原始特征必须是列名唯一的数值字段")
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("APS 原始字段包含无穷值")
    # 一次只检查一组，及早发现 A2 无法计算或衍生列覆盖原始列的情况。
    for group in HISTOGRAM_GROUPS:
        derived = histogram_features(frame, (group,))
        if not frame.columns.intersection(derived.columns).empty:
            raise ValueError(f"直方图 {group} 衍生列与原始字段重名")
    return frame, labels


def _fold_ids(labels: pd.Series, count: int, seed: int) -> np.ndarray:
    if labels.value_counts().min() < count:
        raise ValueError("每类样本数量必须足以支持分层划分")
    indices = np.zeros(len(labels), dtype=int)
    splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=seed)
    for number, (_, held_out) in enumerate(splitter.split(indices, labels), 1):
        indices[held_out] = number
    return indices


def split_plan(labels: pd.Series, outer: int, inner: int, seed: int) -> pd.DataFrame:
    """折号从 1 开始，内层列的 0 表示该行已被当前外层留出。"""
    fold_ids = _fold_ids(labels, outer, seed)
    plan = pd.DataFrame({"row_id": np.arange(len(labels)), "outer_fold": fold_ids})
    for fold in range(1, outer + 1):
        train = np.flatnonzero(fold_ids != fold)
        membership = np.zeros(len(labels), dtype=int)
        membership[train] = _fold_ids(labels.iloc[train], inner, seed)
        plan[f"inner_{fold}"] = membership
    return plan


def _plan(cfg: DictConfig) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict[str, Any]]:
    _validate_config(cfg)
    opt = cfg.ablation
    path = training_path(Path(cfg.data.train_path), Path(cfg.data.test_path))
    fingerprint = digest_file(path)
    frame, labels = _read_samples(path, opt.expected_train_rows, opt.expected_features)
    if int(labels.sum()) != opt.expected_train_positives or digest_file(path) != fingerprint:
        raise ValueError("训练正例数不符或读取期间训练文件已变化")
    splits = split_plan(labels, opt.outer_folds, cfg.evaluate.oof_folds, cfg.seed)
    if "B3" in variants_for(opt) and STRATIFY_COLUMN not in frame:
        raise ValueError(f"分层实验缺少字段 {STRATIFY_COLUMN}")
    if "B2" in variants_for(opt):
        # 每次内层拟合仍要为距离特征独立交叉拟合三折。
        for fold in range(1, opt.outer_folds + 1):
            inner = splits[f"inner_{fold}"]
            sizes = inner[inner > 0].value_counts()
            if sizes.sum() - sizes.max() < 3:
                raise ValueError("距离特征内层训练样本不足三折交叉拟合")
    return frame, labels, splits, identity(cfg, fingerprint, splits)


def _prepare(
    cfg: DictConfig, resume: Path | None
) -> tuple[Path, str, pd.DataFrame, pd.Series, pd.DataFrame]:
    frame, labels, splits, metadata = _plan(cfg)
    run, key = open_run(Path(cfg.ablation.output_dir), resume, metadata, splits)
    return run, key, frame, labels, splits


def _feature_record(features: BaselineFeatures | FeatureUnion) -> dict[str, Any]:
    if isinstance(features, FeatureUnion):
        features = features.named_transformers["raw"]
    generated = [f"numeric__{name}" for name in features.derived_columns_]
    if features.add_indicator:
        # APS 的数值列均在前，SimpleImputer 只在末尾附加训练时实际生成的标记。
        generated.extend(features.encoded_columns_[len(features.retained_columns_) :])
    return {
        "required_raw": features.input_columns_.tolist(),
        "retained_before_encoding": features.retained_columns_.tolist(),
        "generated": generated,
        "selected_added": [name for name in generated if name in features.selected_columns_],
        "selected": features.selected_columns_,
    }


def _process_peak() -> int | None:
    """进程启动以来的驻留峰值，以字节为单位。缺少平台支持时留空。"""
    try:
        if sys.platform == "win32":
            import psutil

            try:
                return int(psutil.Process().memory_info().peak_wset)
            except psutil.Error:
                return None
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
            1 if sys.platform == "darwin" else 1024
        )
    except (ImportError, AttributeError, OSError):
        return None


def _train_estimator(
    cfg: DictConfig, variant: str, frame: pd.DataFrame, labels: pd.Series
) -> tuple[Pipeline, dict[str, Any]]:
    if variant not in BOOST_ARMS:
        estimator = build_classifier(
            cfg,
            add_indicator=variant in ("A1", "A3"),
            histogram_groups=tuple(cfg.ablation.histogram_groups)
            if variant in ("A2", "A3")
            else (),
        )
        estimator.fit(frame, labels)
        forest = estimator.named_steps["forest"]
        parameters = forest.get_params(deep=False)
        forest.n_jobs = 1
        return estimator, {"forest_fit_params": parameters, "fit_device": "cpu"}

    from xgboost import XGBClassifier

    params = boost_parameters(cfg)
    classifier = XGBClassifier(**params)
    raw = BaselineFeatures(
        cfg.data.missing_threshold,
        cfg.features.min_variance,
        cfg.features.corr_threshold,
        native_missing=variant in NATIVE_ARMS,
    )
    features: BaselineFeatures | FeatureUnion = raw
    if variant in ("B2", "B3", "B4"):
        # FeatureUnion 在 fit 阶段调用各自的 fit_transform，推理时只调用 transform。
        distances = DistanceFeatures(
            n_splits=3,
            random_state=cfg.model.random_state,
            stratified=variant in ("B3", "B4"),
            adaptive=variant == "B4",
        )
        features = FeatureUnion([("raw", raw), ("distances", distances)])
    elif variant == "N1":
        density = DensityFeatures(n_splits=3, random_state=cfg.model.random_state)
        features = FeatureUnion([("raw", raw), ("density", density)])
    estimator = Pipeline([("features", features), ("boost", classifier)])
    weights = compute_sample_weight("balanced", labels)
    estimator.fit(frame, labels, boost__sample_weight=weights)
    booster = classifier.get_booster()
    extra: dict[str, Any] = {}
    if variant in ("B2", "B3", "B4", "N1"):
        expected = (
            DENSITY_COLUMNS
            if variant == "N1"
            else (DISTANCE_COLUMNS if variant == "B2" else B3_COLUMNS)
        )
        fitted = estimator.named_steps["features"].named_transformers
        if booster.num_features() != len(fitted["raw"].selected_columns_) + len(expected):
            raise ValueError(f"{variant} 原始列与附加列未完整进入模型")
        if variant == "N1":
            extra["density_features"] = density_contract(
                cfg.model.random_state, frame.columns.tolist()
            )
        else:
            extra["distance_features"] = distance_contract(
                cfg.model.random_state, stratified=variant in ("B3", "B4"), adaptive=variant == "B4"
            )
        if variant in ("B3", "B4"):
            transform = fitted["distances"]
            extra["stratum_edges"] = transform.stratum_edges_.tolist()
            extra["local_support"] = transform.local_support_.tolist()
    actual = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    if (
        actual.split(":")[0] != params["device"]
        or booster.num_boosted_rounds() != params["n_estimators"]
    ):
        raise RuntimeError("实际提升树拟合设备或轮数与配置不符")
    # 训练时可以使用显卡，归档模型统一在 CPU 上推理，不要求读回主机有 CUDA。
    classifier.set_params(device="cpu", n_jobs=1)
    return estimator, {
        "boost_fit_params": params,
        "fit_device": actual,
        "native_missing": variant in NATIVE_ARMS,
        **extra,
    }


def _fit(
    cfg: DictConfig,
    variant: str,
    frame: pd.DataFrame,
    labels: pd.Series,
    inner: np.ndarray,
    directory: Path,
) -> tuple[ClassificationBaseline, dict[str, Any]]:
    """只在内层折外分数上选阈值，随后用当前训练部分重拟合。"""
    if (
        variant not in variants_for(cfg.ablation)
        or len(inner) != len(frame)
        or not labels.index.equals(frame.index)
    ):
        raise ValueError("实验组、折划分或标签行号不匹配")
    probabilities = np.full(len(frame), np.nan)
    times = []
    devices = []
    inner_features = []
    count = cfg.evaluate.oof_folds
    if set(inner) != set(range(1, count + 1)):
        raise ValueError("内层折号不完整")
    for fold in range(1, count + 1):
        valid = inner == fold
        start = time.perf_counter()
        estimator, details = _train_estimator(cfg, variant, frame.iloc[~valid], labels.iloc[~valid])
        times.append(time.perf_counter() - start)
        devices.append(details["fit_device"])
        probabilities[valid] = estimator.predict_proba(frame.iloc[valid])[:, 1]
        inner_features.append(_feature_record(estimator.named_steps["features"]))
        del estimator

    threshold, inner_cost = find_cost_optimal_threshold(
        labels, probabilities, cfg.data.cost.fp, cfg.data.cost.fn, aps_threshold_grid(cfg)
    )
    save_table(
        pd.DataFrame(
            {
                "row_id": frame.index,
                "inner_fold": inner,
                "label": labels.to_numpy(),
                "probability": probabilities,
            }
        ),
        directory / "inner_oof.csv",
    )
    start = time.perf_counter()
    final, details = _train_estimator(cfg, variant, frame, labels)
    times.append(time.perf_counter() - start)
    model = ClassificationBaseline(final, threshold)
    probe = frame.loc[labels.groupby(labels, sort=False).head(32).index]
    before, decision = model.predict_with_probability(probe)
    path = directory / "model.joblib"
    save_artifact(model, path)
    # 仅在本次写入后立刻读回，恢复路径永不加载其他运行的模型。
    loaded = load_artifact(path)
    if not isinstance(loaded, ClassificationBaseline) or loaded.threshold != threshold:
        raise ValueError("模型往返后的类型或阈值不一致")
    after, restored = loaded.predict_with_probability(probe)
    if not after.equals(before) or not restored.equals(decision):
        raise ValueError("模型往返后的概率或决策不一致")
    return loaded, {
        "variant": variant,
        "train_rows": len(labels),
        "threshold": threshold,
        "inner_cost": inner_cost,
        **details,
        "inner_fit_devices": devices,
        "prediction_jobs": 1,
        "fit_seconds": sum(times),
        "inner_fit_seconds": times[:-1],
        "refit_seconds": times[-1],
        "features": _feature_record(final.named_steps["features"]),
        "inner_features": inner_features,
        "model_bytes": path.stat().st_size,
        "roundtrip": True,
        "roundtrip_rows": len(probe),
    }


def _predictions(
    model: ClassificationBaseline, frame: pd.DataFrame, labels: pd.Series, fold: int
) -> pd.DataFrame:
    probabilities, predictions = model.predict_with_probability(frame)
    if not probabilities.index.equals(labels.index):
        raise ValueError("外层样本与预测行号不匹配")
    return pd.DataFrame(
        {
            "row_id": frame.index,
            "fold": fold,
            "label": labels.to_numpy(),
            "probability": probabilities.to_numpy(),
            "threshold": model.threshold,
            "prediction": predictions.to_numpy(),
            "missing_fraction": frame.isna().mean(axis=1).to_numpy(),
        }
    )


def _run_fold(
    cfg: DictConfig,
    variant: str,
    fold: int,
    frame: pd.DataFrame,
    labels: pd.Series,
    membership: np.ndarray,
    directory: Path,
) -> None:
    train = membership > 0
    start = time.perf_counter()
    own_trace = not tracemalloc.is_tracing()
    if own_trace:
        tracemalloc.start()
    try:
        model, info = _fit(
            cfg, variant, frame.iloc[train], labels.iloc[train], membership[train], directory
        )
        table = _predictions(model, frame.iloc[~train], labels.iloc[~train], fold)
        save_table(table, directory / "predictions.csv")
        info.update(
            fold=fold,
            metrics=scores(table, cfg.ablation.high_missing_fraction),
            elapsed_seconds=time.perf_counter() - start,
            peak_traced_bytes=tracemalloc.get_traced_memory()[1],
            process_peak_rss_bytes=_process_peak(),
        )
        save_json(info, directory / "fold.json")
    finally:
        if own_trace:
            tracemalloc.stop()


def _fold_records(
    cfg: DictConfig,
    run: Path,
    key: str,
    frame: pd.DataFrame,
    labels: pd.Series,
    splits: pd.DataFrame,
    *,
    fit_missing: bool,
) -> FoldRecords:
    """先核对所有已完成折，任何一折损坏时都不开始新的拟合。"""
    grid = aps_threshold_grid(cfg)
    raw_missing = frame.isna()
    missing = raw_missing.mean(axis=1)
    derived_missing = (
        histogram_features(frame).isna() if "A2" in variants_for(cfg.ablation) else None
    )
    loaded: FoldRecords = {}
    boost_params = boost_parameters(cfg) if cfg.ablation.boost else None
    forest_params = forest_parameters(cfg)
    strata_values = frame[STRATIFY_COLUMN] if "B3" in variants_for(cfg.ablation) else None
    pending = []
    for name in variants_for(cfg.ablation):
        for fold in range(1, cfg.ablation.outer_folds + 1):
            directory = run / name / f"fold-{fold:02d}"
            membership = splits[f"inner_{fold}"]
            if (directory / "complete.json").is_file():
                loaded[name, fold] = read_fold(
                    directory,
                    key,
                    name,
                    fold,
                    labels,
                    membership,
                    missing,
                    grid,
                    cfg.ablation.high_missing_fraction,
                    raw_missing=raw_missing,
                    missing_threshold=cfg.data.missing_threshold,
                    derived_missing=derived_missing,
                    boost_params=boost_params,
                    forest_params=forest_params,
                    strata_values=strata_values,
                )
            else:
                pending.append((name, fold, directory))
    # 先核对所有已完成的可比模型，即便同折 A0 尚未完成，也核对 B0 和 B1。
    if boost_params is not None:
        for fold in range(1, cfg.ablation.outer_folds + 1):
            completed = [
                loaded[name, fold][1] for name in ("A0", *BOOST_ARMS) if (name, fold) in loaded
            ]
            for info in completed[1:]:
                if any(
                    info[field] != completed[0][field] for field in ("features", "inner_features")
                ):
                    raise ValueError("已完成折的提升树与基线特征选择不一致")
    if fit_missing:
        for name, fold, directory in pending:
            print(f"{name} fold {fold}/{cfg.ablation.outer_folds}", flush=True)
            membership = splits[f"inner_{fold}"]
            _run_fold(cfg, name, fold, frame, labels, membership.to_numpy(), directory)
            loaded[name, fold] = read_fold(
                directory,
                key,
                name,
                fold,
                labels,
                membership,
                missing,
                grid,
                cfg.ablation.high_missing_fraction,
                raw_missing=raw_missing,
                missing_threshold=cfg.data.missing_threshold,
                derived_missing=derived_missing,
                boost_params=boost_params,
                forest_params=forest_params,
                strata_values=strata_values,
                fresh=True,
            )
    return loaded


def _aggregate(cfg: DictConfig, records: FoldRecords) -> dict[str, Any]:
    variants = variants_for(cfg.ablation)
    if len(records) != len(variants) * cfg.ablation.outer_folds:
        raise ValueError("比较结果不完整，不允许进入官方复评")
    tables: dict[str, pd.DataFrame] = {}
    results: dict[str, list[dict[str, Any]]] = {}
    for name in variants:
        parts = []
        results[name] = []
        for fold in range(1, cfg.ablation.outer_folds + 1):
            table, info = records[name, fold]
            parts.append(table)
            results[name].append(info)
        tables[name] = pd.concat(parts).sort_values("row_id").reset_index(drop=True)
    return summarize(tables, results, cfg.ablation, cfg.seed)


def _verified_summary(cfg: DictConfig, run: Path, records: FoldRecords) -> dict[str, Any]:
    summary = _aggregate(cfg, records)
    if load_json(run / "summary.json") != summary:
        raise ValueError("重算的比较结果与已冻结记录不一致")
    return summary


def preflight(cfg: DictConfig, resume: Path | None = None) -> dict[str, Any]:
    """只检查开发数据和已有折，不创建运行、不拟合、不读取官方测试表。"""
    frame, labels, splits, metadata = _plan(cfg)
    records: FoldRecords = {}
    complete = False
    if resume is not None:
        run, key = open_run(Path(cfg.ablation.output_dir), resume, metadata, splits)
        with exclusive_run(run, read_only=True):
            complete = (run / "complete.json").is_file()
            if complete:
                verify(run, key, REPORT_FILES)
            records = _fold_records(cfg, run, key, frame, labels, splits, fit_missing=False)
            if complete:
                _verified_summary(cfg, run, records)

    def counts(values: pd.Series) -> dict[str, int]:
        positives = int(values.sum())
        return {"rows": len(values), "positive": positives, "negative": len(values) - positives}

    variants = variants_for(cfg.ablation)
    folds = []
    for fold in range(1, cfg.ablation.outer_folds + 1):
        valid = splits["outer_fold"] == fold
        folds.append(
            {
                "fold": fold,
                "train": counts(labels[~valid]),
                "validation": counts(labels[valid]),
                "completed": [name for name in variants if (name, fold) in records],
                "pending": [name for name in variants if (name, fold) not in records],
            }
        )
    tasks = len(folds) * len(variants)
    per_task = cfg.evaluate.oof_folds + 1
    remaining = (tasks - len(records)) * per_task
    return {
        "stage": "preflight",
        "run_id": resume.resolve().name if resume is not None else None,
        "report_verified": complete,
        "train_sha256": metadata["train_sha256"],
        "splits_sha256": metadata["splits_sha256"],
        "seed": cfg.seed,
        "train": counts(labels),
        "raw_features": frame.shape[1],
        "folds": folds,
        "inner_folds": cfg.evaluate.oof_folds,
        "completed_variant_folds": len(records),
        "total_fits": tasks * per_task,
        "remaining_fits": remaining,
        "remaining_trees": remaining * cfg.model.n_estimators,
    }


def compare(cfg: DictConfig, resume: Path | None = None) -> Path:
    """独立运行特征对照，允许从同一协议的已完成折恢复。"""
    run, key, frame, labels, splits = _prepare(cfg, resume)
    print(f"Run: {run}", flush=True)
    with exclusive_run(run):
        complete = (run / "complete.json").is_file()
        if complete:
            verify(run, key, REPORT_FILES)
        records = _fold_records(cfg, run, key, frame, labels, splits, fit_missing=not complete)
        if complete:
            _verified_summary(cfg, run, records)
        else:
            write_report(run, _aggregate(cfg, records), records)
            seal(run, key, REPORT_FILES)
    return run


def reevaluate(cfg: DictConfig, run_dir: Path, candidate: str) -> Path:
    """显式复评。核实选择并冻结所有模型和阈值后，才打开官方测试表。"""
    if cfg.ablation.boost:
        raise ValueError("提升树协议仅用于训练集对照，不能进入官方复评")
    run, key, frame, labels, splits = _prepare(cfg, run_dir)
    with exclusive_run(run):
        verify(run, key, REPORT_FILES)
        records = _fold_records(cfg, run, key, frame, labels, splits, fit_missing=False)
        summary = _verified_summary(cfg, run, records)
        if candidate != "A0" and candidate not in summary["eligible"]:
            raise ValueError("候选未达到晋级条件，保留 A0 并等待人工决策")
        return _official_run(cfg, run, key, frame, labels, candidate)


def _official_run(
    cfg: DictConfig, run: Path, key: str, frame: pd.DataFrame, labels: pd.Series, candidate: str
) -> Path:
    """调用方在核验、重训、冻结和计分的全过程持有运行锁。"""
    variants = ["A0"] if candidate == "A0" else ["A0", candidate]
    output = new_directory(run / "official")
    inner = _fold_ids(labels, cfg.evaluate.oof_folds, cfg.seed)
    models = {}
    frozen = {}
    for name in variants:
        directory = output / name
        models[name], info = _fit(cfg, name, frame, labels, inner, directory)
        save_json(info, directory / "fit.json")
        frozen[name] = {
            "threshold": info["threshold"],
            "model_sha256": digest_file(directory / "model.joblib"),
        }
    save_json({"comparison": key, "models": frozen}, output / "frozen.json")
    test_path = Path(cfg.data.test_path).resolve()
    if test_path.samefile(cfg.data.train_path):
        raise ValueError("官方测试文件不得与训练文件相同")
    test_hash = digest_file(test_path)
    test, truth = _read_samples(
        test_path, cfg.ablation.expected_test_rows, cfg.ablation.expected_features
    )
    if set(frame.columns) != set(test.columns) or digest_file(test_path) != test_hash:
        raise ValueError("官方测试字段不匹配或测试文件已变化")
    overlap = check_aps_holdout(frame.assign(**{"class": labels}), test.assign(**{"class": truth}))
    results = {}
    for name, model in models.items():
        table = _predictions(model, test, truth, 0)
        save_table(table, output / name / "predictions.csv")
        if digest_file(output / name / "model.joblib") != frozen[name]["model_sha256"]:
            raise ValueError("官方复评期间冻结模型已变化")
        results[name] = scores(table, cfg.ablation.high_missing_fraction)
    save_json(
        {
            "stage": "official_reassessment",
            "public_test_previously_explored": True,
            "aps_shared_records": overlap,
            "candidate": candidate,
            "run_id": output.name,
            "test_sha256": test_hash,
            "results": results,
            "comparison": key,
        },
        output / "official.json",
    )
    model_files = (
        f"{name}/{file}"
        for name in variants
        for file in ("fit.json", "inner_oof.csv", "model.joblib", "predictions.csv")
    )
    seal(output, key, ("frozen.json", "official.json", *model_files))
    return output
