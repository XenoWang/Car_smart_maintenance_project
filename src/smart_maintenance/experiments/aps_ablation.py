"""APS 单变量特征实验。比较阶段的所有划分只来自训练文件。"""

from __future__ import annotations

import sys
import time
import tracemalloc
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf, open_dict
from sklearn.model_selection import StratifiedKFold

from smart_maintenance.config import load_config
from smart_maintenance.data.aps_features import HISTOGRAM_GROUPS, bin_names
from smart_maintenance.data.loaders import load_aps_table
from smart_maintenance.data.preprocessing import binarize_target
from smart_maintenance.evaluate.metrics import find_cost_optimal_threshold
from smart_maintenance.experiments.aps_report import VARIANTS, scores, summarize, write_report
from smart_maintenance.experiments.aps_store import (
    FOLD_FILES,
    REPORT_FILES,
    digest_file,
    exclusive_run,
    identity,
    new_directory,
    open_run,
    read_fold,
    save_table,
    seal,
    verify,
)
from smart_maintenance.models.baseline import BaselineFeatures, ClassificationBaseline
from smart_maintenance.pipeline import aps_threshold_grid, build_classifier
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
        raise ValueError("只能对 APS 的 class 标签执行随机森林对照")
    if cfg.experiment.resume or cfg.data.drop_columns:
        raise ValueError("实验必须使用原始传感器表，从零拟合森林")
    aps_threshold_grid(cfg)
    opt = cfg.ablation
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
    if not 0 < opt.confidence < 1 or not 0 <= opt.high_missing_fraction <= 1:
        raise ValueError("区间置信水平或高缺失比例不合法")
    if tuple(opt.histogram_groups) != HISTOGRAM_GROUPS:
        raise ValueError("必须使用已确认的七组 APS 直方图")
    if type(cfg.seed) is not int or type(cfg.model.random_state) is not int:
        raise ValueError("实验必须指定整数随机种子")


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
    for group in HISTOGRAM_GROUPS:
        names = bin_names(group)
        if not set(names).issubset(frame.columns) or (frame[names] < 0).any().any():
            raise ValueError(f"直方图 {group} 缺少原始分箱或包含负计数")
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


def _prepare(
    cfg: DictConfig, resume: Path | None
) -> tuple[Path, str, pd.DataFrame, pd.Series, pd.DataFrame]:
    _validate_config(cfg)
    opt = cfg.ablation
    path = Path(cfg.data.train_path).resolve()
    if path.name.casefold() == "aps_failure_test_set.csv" or (
        Path(cfg.data.train_path).absolute() == Path(cfg.data.test_path).absolute()
    ):
        raise ValueError("禁止使用官方测试文件进行对照")
    fingerprint = digest_file(path)
    frame, labels = _read_samples(path, opt.expected_train_rows, opt.expected_features)
    if int(labels.sum()) != opt.expected_train_positives or digest_file(path) != fingerprint:
        raise ValueError("训练正例数不符或读取期间训练文件已变化")
    splits = split_plan(labels, opt.outer_folds, cfg.evaluate.oof_folds, cfg.seed)
    metadata = identity(cfg, fingerprint, splits)
    run, key = open_run(Path(opt.output_dir), resume, metadata, splits)
    return run, key, frame, labels, splits


def _feature_record(features: BaselineFeatures) -> dict[str, Any]:
    generated = [f"numeric__{name}" for name in features.derived_columns_]
    if features.add_indicator:
        generated = [
            name
            for name in features.encoded_columns_
            if name.startswith("numeric__missingindicator_")
        ]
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

            return int(psutil.Process().memory_info().peak_wset)
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
            1 if sys.platform == "darwin" else 1024
        )
    except (ImportError, AttributeError, OSError):
        return None


def _fit(
    cfg: DictConfig,
    variant: str,
    frame: pd.DataFrame,
    labels: pd.Series,
    inner: np.ndarray,
    directory: Path,
) -> tuple[ClassificationBaseline, dict[str, Any]]:
    """只在内层折外分数上选阈值，随后用当前训练部分重拟合。"""
    if variant not in VARIANTS or len(inner) != len(frame) or not labels.index.equals(frame.index):
        raise ValueError("实验组、折划分或标签行号不匹配")
    make_estimator = partial(
        build_classifier,
        cfg,
        add_indicator=variant == "A1",
        histogram_groups=tuple(cfg.ablation.histogram_groups) if variant == "A2" else (),
    )
    probabilities = np.full(len(frame), np.nan)
    times = []
    inner_features = []
    count = cfg.evaluate.oof_folds
    if set(inner) != set(range(1, count + 1)):
        raise ValueError("内层折号不完整")
    for fold in range(1, count + 1):
        valid = inner == fold
        estimator = make_estimator()
        start = time.perf_counter()
        estimator.fit(frame.iloc[~valid], labels.iloc[~valid])
        times.append(time.perf_counter() - start)
        # 训练时树并行，概率按固定树序累加，避免临界阈值受线程调度影响。
        estimator.named_steps["forest"].n_jobs = 1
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
    final = make_estimator()
    start = time.perf_counter()
    final.fit(frame, labels)
    times.append(time.perf_counter() - start)
    forest = final.named_steps["forest"]
    parameters = forest.get_params(deep=False)
    forest.n_jobs = 1
    model = ClassificationBaseline(final, threshold)
    probe = frame.loc[labels.groupby(labels, sort=False).head(32).index]
    before = model.predict_proba(probe)
    decision = model.predict(probe)
    path = directory / "model.joblib"
    save_artifact(model, path)
    # 仅在本次写入后立刻读回，恢复路径永不加载其他运行的模型。
    loaded = load_artifact(path)
    if not (
        isinstance(loaded, ClassificationBaseline)
        and loaded.threshold == threshold
        and loaded.predict_proba(probe).equals(before)
        and loaded.predict(probe).equals(decision)
    ):
        raise ValueError("模型往返后的概率或决策不一致")
    return loaded, {
        "variant": variant,
        "train_rows": len(labels),
        "threshold": threshold,
        "inner_cost": inner_cost,
        "forest_fit_params": parameters,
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
    probabilities = model.predict_proba(frame)["pos"]
    if not probabilities.index.equals(labels.index):
        raise ValueError("外层样本与预测行号不匹配")
    return pd.DataFrame(
        {
            "row_id": frame.index,
            "fold": fold,
            "label": labels.to_numpy(),
            "probability": probabilities.to_numpy(),
            "threshold": model.threshold,
            "prediction": model.predict(frame).to_numpy(),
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
    key: str,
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
        seal(directory, key, FOLD_FILES)
    finally:
        if own_trace:
            tracemalloc.stop()


def _collect(
    cfg: DictConfig,
    run: Path,
    key: str,
    frame: pd.DataFrame,
    labels: pd.Series,
    splits: pd.DataFrame,
    *,
    fit_missing: bool,
) -> dict[str, Any]:
    tables: dict[str, pd.DataFrame] = {}
    results: dict[str, list[dict[str, Any]]] = {}
    for name in VARIANTS:
        parts = []
        results[name] = []
        for fold in range(1, cfg.ablation.outer_folds + 1):
            directory = run / name / f"fold-{fold:02d}"
            if not (directory / "complete.json").is_file():
                if not fit_missing:
                    raise ValueError("比较结果不完整，不允许进入官方复评")
                print(f"{name} fold {fold}/{cfg.ablation.outer_folds}", flush=True)
                _run_fold(
                    cfg,
                    name,
                    fold,
                    frame,
                    labels,
                    splits[f"inner_{fold}"].to_numpy(),
                    directory,
                    key,
                )
            valid = labels[splits["outer_fold"] == fold]
            table, info = read_fold(directory, key, name, fold, valid)
            parts.append(table)
            results[name].append(info)
        tables[name] = pd.concat(parts).sort_values("row_id").reset_index(drop=True)
    return summarize(tables, results, cfg.ablation, cfg.seed)


def compare(cfg: DictConfig, resume: Path | None = None) -> Path:
    """独立运行三组对照，允许从同一次运行的已完成折恢复。"""
    run, key, frame, labels, splits = _prepare(cfg, resume)
    print(f"Run: {run}", flush=True)
    with exclusive_run(run):
        complete = (run / "complete.json").is_file()
        if complete:
            verify(run, key, REPORT_FILES)
        summary = _collect(cfg, run, key, frame, labels, splits, fit_missing=not complete)
        if not complete:
            write_report(run, summary)
            seal(run, key, REPORT_FILES)
        elif load_json(run / "summary.json") != summary:
            raise ValueError("重算的比较结果与已冻结记录不一致")
    return run


def reevaluate(cfg: DictConfig, run_dir: Path, candidate: str) -> Path:
    """显式复评。核实选择并冻结所有模型和阈值后，才打开官方测试表。"""
    run, key, frame, labels, splits = _prepare(cfg, run_dir)
    with exclusive_run(run):
        verify(run, key, REPORT_FILES)
        summary = _collect(cfg, run, key, frame, labels, splits, fit_missing=False)
        if load_json(run / "summary.json") != summary:
            raise ValueError("候选依据与冻结记录不一致")
    if candidate != "A0" and candidate not in summary["eligible"]:
        raise ValueError("候选未达到晋级条件，保留 A0 并等待人工决策")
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
    results = {}
    for name, model in models.items():
        table = _predictions(model, test, truth, 0)
        save_table(table, output / name / "predictions.csv")
        results[name] = scores(table, cfg.ablation.high_missing_fraction)
    save_json(
        {
            "stage": "official_reassessment",
            "public_test_previously_explored": True,
            "test_sha256": test_hash,
            "results": results,
            "comparison": key,
        },
        output / "official.json",
    )
    return output
