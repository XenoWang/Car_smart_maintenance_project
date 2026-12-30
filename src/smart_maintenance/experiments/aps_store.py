"""APS 实验的运行身份、逐折提交与恢复检查。"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from smart_maintenance.data.aps_features import HISTOGRAM_GROUPS, bin_names, derived_names
from smart_maintenance.evaluate.metrics import find_cost_optimal_threshold
from smart_maintenance.experiments.aps_density import DENSITY_COLUMNS
from smart_maintenance.experiments.aps_distance import (
    B3_COLUMNS,
    DISTANCE_COLUMNS,
    MIN_SUPPORT,
    PRIOR_SUPPORT,
    STRATA_QUANTILES,
    STRATIFY_COLUMN,
)
from smart_maintenance.experiments.aps_report import BOOST_ARMS, NATIVE_ARMS, scores
from smart_maintenance.utils.io import atomic_output, load_json, save_json

FOLD_FILES = ("model.joblib", "inner_oof.csv", "predictions.csv", "fold.json")
REPORT_FILES = ("summary.json", "report.md", "comparison.png", "precision_recall.png")


def training_path(path: Path, test: Path) -> Path:
    """在打开文件或计算摘要前排除官方表及其指向相同文件的别名。"""
    source = path.resolve()
    canonical = "aps_failure_test_set.csv"
    if path.name.casefold() == canonical or source.name.casefold() == canonical:
        raise ValueError("禁止使用官方测试文件进行对照")
    for other in (test, source.with_name(canonical)):
        if source == other.resolve() or (other.is_file() and source.samefile(other)):
            raise ValueError("禁止使用官方测试文件进行对照")
    return source


def distance_contract(
    seed: int, *, stratified: bool = False, adaptive: bool = False
) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "columns": list(B3_COLUMNS if stratified else DISTANCE_COLUMNS),
        "required_bins": [name for group in HISTOGRAM_GROUPS for name in bin_names(group)],
        "crossfit_folds": 3,
        "random_state": seed,
    }
    if adaptive:
        contract.update(
            stratum=STRATIFY_COLUMN, quantiles=list(STRATA_QUANTILES), prior_support=PRIOR_SUPPORT
        )
    elif stratified:
        contract.update(
            stratum=STRATIFY_COLUMN, quantiles=list(STRATA_QUANTILES), min_support=MIN_SUPPORT
        )
    return contract


def density_contract(seed: int, columns: list[str]) -> dict[str, Any]:
    return {
        "columns": list(DENSITY_COLUMNS),
        "required_raw": columns,
        "crossfit_folds": 3,
        "random_state": seed,
        "neighbors": [20, 100],
        "min_raw_fraction": 0.5,
        "min_shape_groups": 4,
    }


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_object(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def save_table(table: pd.DataFrame, path: Path) -> None:
    with atomic_output(path) as temp:
        table.to_csv(temp, index=False, lineterminator="\n")


def new_directory(root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = root / f"{stamp}-{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


@contextmanager
def exclusive_run(run: Path, *, read_only: bool = False) -> Iterator[None]:
    """拒绝同时恢复同一目录。进程退出时操作系统释放文件锁。"""
    with (run / ".lock").open("rb" if read_only else "a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("无法锁定实验目录，请确认没有其他进程正在写入") from exc
        yield


def identity(cfg: DictConfig, train_hash: str, splits: pd.DataFrame) -> dict[str, Any]:
    package = Path(__file__).resolve().parents[1]
    sources = {
        path.relative_to(package).as_posix(): digest_file(path)
        for path in sorted(package.rglob("*.py"))
    }
    # 只保存实验所需字段，不导出全局环境或追踪服务配置。
    config = {
        name: OmegaConf.to_container(cfg[name], resolve=True)
        for name in ("data", "model", "features", "evaluate", "ablation")
    }
    protocol = "aps-boost-v1" if cfg.ablation.boost else "aps-nested-v1"
    if cfg.ablation.get("b2", False):
        protocol = "aps-distance-v1"
    if cfg.ablation.get("b3", False):
        protocol = "aps-stratified-v1"
    if cfg.ablation.get("b4", False):
        protocol = "aps-adaptive-density-v1"
    return {
        "protocol": protocol,
        "seed": cfg.seed,
        "config": config,
        "train_sha256": train_hash,
        "source_sha256": digest_object(sources),
        "splits_sha256": hashlib.sha256(
            splits.to_csv(index=False, lineterminator="\n").encode()
        ).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "system": platform.system(),
            **({"xgboost": version("xgboost")} if cfg.ablation.boost else {}),
            **{
                name: version(name)
                for name in (
                    "smart-maintenance",
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "joblib",
                    "omegaconf",
                )
            },
        },
    }


def open_run(
    root: Path, resume: Path | None, metadata: dict[str, Any], splits: pd.DataFrame
) -> tuple[Path, str]:
    if resume is None:
        run = new_directory(root)
        save_table(splits, run / "splits.csv")
        save_json({"run_id": run.name, **metadata}, run / "manifest.json")
    else:
        run = resume.resolve(strict=True)
        if run.parent != root.resolve() or not run.is_dir():
            raise ValueError("恢复目录必须是本实验输出根目录下的一次运行")
        if digest_object(load_json(run / "manifest.json")) != digest_object(
            {"run_id": run.name, **metadata}
        ):
            raise ValueError("实验身份不一致，数据、配置、代码、环境或划分已经变化")
    if digest_file(run / "splits.csv") != metadata["splits_sha256"]:
        raise ValueError("保存的折划分已损坏")
    return run, digest_object({"run_id": run.name, **metadata})


def _marker(directory: Path, key: str, files: tuple[str, ...]) -> dict[str, Any]:
    return {
        "identity": key,
        "directory": directory.name,
        "files": {name: digest_file(directory / name) for name in files},
    }


def seal(directory: Path, key: str, files: tuple[str, ...]) -> None:
    """所有产物成功落盘后才发布完成标记。"""
    save_json(_marker(directory, key, files), directory / "complete.json")


def verify(directory: Path, key: str, files: tuple[str, ...]) -> None:
    if load_json(directory / "complete.json") != _marker(directory, key, files):
        raise ValueError(f"实验产物与完成标记不匹配: {directory.name}")


def _check_features(
    record: dict[str, Any],
    variant: str,
    missing: pd.DataFrame,
    training: pd.Series,
    missing_threshold: float,
    derived_missing: pd.DataFrame | None,
) -> None:
    """晋级依赖实际入选的新增列，不能直接信任归档中的入选数量。"""
    selected = record["selected"]
    generated = record["generated"]
    kept = record["retained_before_encoding"]
    histograms = HISTOGRAM_GROUPS if variant in ("A2", "A3") else ()
    derived = [name for group in histograms for name in derived_names(group)]
    rates = missing.loc[training].mean()
    if derived:
        if derived_missing is None:
            raise ValueError("缺少直方图缺失掩码")
        rates = pd.concat([rates, derived_missing.loc[training, derived].mean()])
    if kept != rates.index[(rates <= missing_threshold) & (rates < 1)].tolist():
        raise ValueError("保留列与训练折的缺失率筛选不一致")
    bins = {name for group in histograms for name in bin_names(group)}
    raw = [name for name in kept if name not in derived]
    required = set(raw) | bins
    if (
        not required <= set(missing.columns)
        or record["required_raw"] != [col for col in missing.columns if col in required]
        or len(set(kept)) != len(kept)
    ):
        raise ValueError("原始输入与折内保留列或必需分箱不一致")
    expected = [f"numeric__{name}" for name in derived]
    possible = {f"numeric__{name}" for name in kept}
    if variant in ("A1", "A3"):
        indicators = [f"numeric__missingindicator_{name}" for name in raw if rates[name] > 0]
        expected.extend(indicators)
        possible.update(indicators)
    if generated != expected:
        raise ValueError("生成记录与原始缺失标记或直方图衍生列不一致")
    if (
        not selected
        or len(set(selected)) != len(selected)
        or len(set(generated)) != len(generated)
        or not set(selected) <= possible
        or record["selected_added"] != [name for name in generated if name in selected]
    ):
        raise ValueError("入选特征与生成记录不一致")


def boost_parameters(cfg: DictConfig) -> dict[str, Any]:
    """训练与归档核验共用实际的提升树构造参数。"""
    return {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "device": cfg.ablation.boost_device,
        "n_estimators": cfg.model.n_estimators,
        "max_depth": cfg.ablation.boost_depth,
        "learning_rate": cfg.ablation.boost_learning_rate,
        "random_state": cfg.model.random_state,
        "n_jobs": cfg.model.n_jobs,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
    }


def forest_parameters(cfg: DictConfig) -> dict[str, Any]:
    """仅检查已由项目固定的参数，避免把库的其他默认值当作跨版本要求。"""
    return {
        k: cfg.model[k]
        for k in ("n_estimators", "max_depth", "n_jobs", "class_weight", "random_state")
    }


def check_strata(
    info: dict[str, Any],
    labels: pd.Series,
    train: pd.Series,
    strata_values: pd.Series,
    derived_missing: pd.DataFrame,
) -> None:
    """用该折真实训练部分重算边界和每组每类有效直方图数。"""
    values = strata_values[train].to_numpy(dtype=float)
    observed = np.isfinite(values)
    edges = np.quantile(values[observed], STRATA_QUANTILES) if observed.any() else np.empty(0)
    layer = np.searchsorted(edges, values, side="left")
    outcomes = labels[train].to_numpy()
    expected = []
    for group in HISTOGRAM_GROUPS:
        valid = observed & ~derived_missing.loc[train, f"{group}_ratio_000"].to_numpy()
        expected.append(
            [
                np.bincount(
                    layer[valid & (outcomes == label)], minlength=len(STRATA_QUANTILES) + 1
                ).tolist()
                for label in (0, 1)
            ]
        )
    if info.get("stratum_edges") != edges.tolist() or info.get("local_support") != expected:
        raise ValueError("分层边界或有效样本数与外层训练部分不符")


def _check_strata_metadata(info: dict[str, Any], outcomes: pd.Series) -> None:
    edges = info.get("stratum_edges")
    counts = info.get("local_support")
    if (
        not isinstance(edges, list)
        or len(edges) not in (0, len(STRATA_QUANTILES))
        or any(type(x) not in (int, float) or not np.isfinite(x) for x in edges)
        or edges != sorted(edges)
        or not isinstance(counts, list)
        or len(counts) != len(HISTOGRAM_GROUPS)
    ):
        raise ValueError("分层边界或有效样本数无效")
    maximum = [int((outcomes == label).sum()) if edges else 0 for label in (0, 1)]
    for group in counts:
        if not isinstance(group, list) or len(group) != 2:
            raise ValueError("分层有效样本数的类别不完整")
        for label, values in enumerate(group):
            if (
                not isinstance(values, list)
                or len(values) != len(STRATA_QUANTILES) + 1
                or any(type(n) is not int or n < 0 for n in values)
                or sum(values) > maximum[label]
            ):
                raise ValueError("分层有效样本数超出该类训练样本范围")


def read_fold(
    directory: Path,
    key: str,
    variant: str,
    fold: int,
    labels: pd.Series,
    membership: pd.Series,
    missing_fraction: pd.Series,
    grid: np.ndarray,
    high_missing: float,
    *,
    raw_missing: pd.DataFrame,
    missing_threshold: float,
    derived_missing: pd.DataFrame | None,
    boost_params: dict[str, Any] | None,
    forest_params: dict[str, Any],
    strata_values: pd.Series | None = None,
    fresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """对照原始行号和内层折外概率核验记录，不反序列化历史森林。"""
    if not fresh:
        verify(directory, key, FOLD_FILES)
    table, info = read_fold_outputs(
        directory,
        variant,
        fold,
        labels,
        membership,
        missing_fraction,
        grid,
        high_missing,
        boost_params,
        forest_params,
    )
    train = membership > 0
    if variant in ("B3", "B4"):
        if strata_values is None or derived_missing is None:
            raise ValueError("缺少分层或直方图原始信息")
        check_strata(info, labels, train, strata_values, derived_missing)
    if variant == "N1" and info["density_features"]["required_raw"] != raw_missing.columns.tolist():
        raise ValueError("邻域特征原始字段顺序与训练数据不符")
    _check_features(
        info["features"], variant, raw_missing, train, missing_threshold, derived_missing
    )
    for index, record in enumerate(info["inner_features"], 1):
        _check_features(
            record,
            variant,
            raw_missing,
            train & (membership != index),
            missing_threshold,
            derived_missing,
        )
    if fresh:
        seal(directory, key, FOLD_FILES)
    return table, info


def read_fold_outputs(
    directory: Path,
    variant: str,
    fold: int,
    labels: pd.Series,
    membership: pd.Series,
    missing_fraction: pd.Series,
    grid: np.ndarray,
    high_missing: float,
    boost_params: dict[str, Any] | None,
    forest_params: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """从已核验摘要的折记录重算决策和指标，供恢复与跨版本归档分析共用。"""
    info = load_json(directory / "fold.json")
    table = pd.read_csv(directory / "predictions.csv", float_precision="round_trip")
    inner = pd.read_csv(directory / "inner_oof.csv", float_precision="round_trip")
    train = membership > 0
    held_out = labels[~train]
    if info["variant"] != variant or info["fold"] != fold:
        raise ValueError("折记录的组别或折号不匹配")
    if len(info["inner_features"]) != membership[train].nunique():
        raise ValueError("内层特征记录与折数不一致")
    if variant in BOOST_ARMS:
        devices = [info["fit_device"], *info["inner_fit_devices"]]
        if (
            info["native_missing"] is not (variant in NATIVE_ARMS)
            or boost_params is None
            or digest_object(info.get("boost_fit_params")) != digest_object(boost_params)
            or len(devices) != len(info["inner_features"]) + 1
            or any(device.split(":")[0] != boost_params["device"] for device in devices)
        ):
            raise ValueError("提升树训练设备、参数或缺失处理方式不符")
        if variant in ("B2", "B3", "B4") and info.get("distance_features") != distance_contract(
            boost_params["random_state"],
            stratified=variant in ("B3", "B4"),
            adaptive=variant == "B4",
        ):
            raise ValueError("分布距离特征与交叉拟合协议不一致")
        if variant in ("B3", "B4"):
            _check_strata_metadata(info, labels[train])
        if variant == "N1":
            record = info.get("density_features")
            raw = record.get("required_raw") if isinstance(record, dict) else None
            if (
                not isinstance(raw, list)
                or not raw
                or not all(isinstance(name, str) for name in raw)
                or len(set(raw)) != len(raw)
                or record != density_contract(boost_params["random_state"], raw)
            ):
                raise ValueError("邻域密度记录或交叉拟合协议不一致")
    else:
        saved = info.get("forest_fit_params")
        if not isinstance(saved, dict) or any(
            k not in saved or digest_object(saved[k]) != digest_object(value)
            for k, value in forest_params.items()
        ):
            raise ValueError("随机森林参数与冻结配置不一致")
    if not (
        info["train_rows"] == int(train.sum())
        and info["roundtrip"] is True
        and info["model_bytes"] == (directory / "model.joblib").stat().st_size
        and np.array_equal(inner["row_id"], labels[train].index)
        and np.array_equal(inner["inner_fold"], membership[train])
        and np.array_equal(inner["label"], labels[train])
        and inner["probability"].between(0, 1).all()
    ):
        raise ValueError("内层折外预测与划分、标签或拟合记录不一致")
    threshold, cost = find_cost_optimal_threshold(
        inner["label"], inner["probability"], 10, 500, thresholds=grid
    )
    if (threshold, cost) != (info["threshold"], info["inner_cost"]):
        raise ValueError("保存的阈值或成本与内层折外概率不一致")
    if not (
        np.array_equal(table["row_id"], held_out.index)
        and np.array_equal(table["label"], held_out)
        and np.array_equal(table["missing_fraction"], missing_fraction[~train])
        and table["fold"].eq(fold).all()
        and table["threshold"].eq(threshold).all()
        and table["probability"].between(0, 1).all()
        and np.array_equal(table["prediction"], table["probability"] >= threshold)
    ):
        raise ValueError("折预测与已冻结划分、标签或阈值不一致")
    if scores(table, high_missing) != info["metrics"]:
        raise ValueError("外层折指标与逐行预测不一致")
    if boost_params is not None and variant in ("A2", *BOOST_ARMS):
        # 仅在内存保留已验真的内层记录。限误报阈值不接触外层标签。
        info["_inner_oof"] = inner
    return table, info
