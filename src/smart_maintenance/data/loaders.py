"""各数据集加载器: 统一读入 + 必需列校验 + parquet 缓存."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from pandas.io.common import get_handle

from smart_maintenance.evaluate.metrics import require_real_input
from smart_maintenance.utils.io import is_aps_header, validated_csv_header
from smart_maintenance.utils.logging import get_logger

log = get_logger(__name__)

CACHE_DIR = Path("data/.cache")
VEHICLE_TARGET = "Need_Maintenance"
LOGISTICS_TARGET = "Maintenance_Required"

# VED 动态数据列与轻量 dtype (节省内存)
VED_DTYPES = {
    "DayNum": "float32",
    "VehId": "int32",
    "Trip": "int32",
    "Timestamp(ms)": "float64",
    "Latitude[deg]": "float32",
    "Longitude[deg]": "float32",
    "Vehicle Speed[km/h]": "float32",
    "MAF[g/sec]": "float32",
    "Engine RPM[RPM]": "float32",
    "Absolute Load[%]": "float32",
    "OAT[DegC]": "float32",
    "Outside Air Temperature[DegC]": "float32",
    "Fuel Rate[L/hr]": "float32",
    "Air Conditioning Power[kW]": "float32",
    "Air Conditioning Power[Watts]": "float32",
    "Heater Power[Watts]": "float32",
    "HV Battery Current[A]": "float32",
    "HV Battery SOC[%]": "float32",
    "HV Battery Voltage[V]": "float32",
    "Short Term Fuel Trim Bank 1[%]": "float32",
    "Short Term Fuel Trim Bank 2[%]": "float32",
    "Long Term Fuel Trim Bank 1[%]": "float32",
    "Long Term Fuel Trim Bank 2[%]": "float32",
}


def validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    """校验必需列存在, 缺失时报错并列出实际列."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"缺少必需列 {missing}, 实际列: {list(df.columns)}")


def _cached(name: str, loader: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """parquet 缓存: 避免重复解析大文件."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{name}.parquet"
    if cache_file.exists():
        log.info("cache_hit", name=name)
        return pd.read_parquet(cache_file)
    df = loader()
    df.to_parquet(cache_file)
    return df


def _read_csv(
    path: str | Path,
    *,
    skiprows: int = 0,
    na_values: list[str] | None = None,
    dtype: dict[str, str] | None = None,
) -> pd.DataFrame:
    """表头与正文使用相同的压缩格式推断，先检查原名，再按规范化列名读入。"""
    source = Path(path)
    with get_handle(source, "r", encoding="utf-8-sig", compression="infer") as opened:
        stream = iter(opened.handle)
        for _ in range(skiprows):
            next(stream, None)
        header = validated_csv_header(stream)
    return pd.read_csv(
        source,
        skiprows=skiprows,
        header=0,
        index_col=False,
        names=header,
        na_values=na_values,
        dtype=dtype,
        low_memory=False,
    )


def load_vehicle_maintenance(path: str | Path, *, target: str = VEHICLE_TARGET) -> pd.DataFrame:
    """Kaggle Vehicle Maintenance Data: 20 列, 目标 Need_Maintenance."""
    df = _read_csv(path)
    validate_columns(df, [target])
    return df


def load_logistics(
    path: str | Path,
    file: str = "logistics_dataset_with_maintenance_required.csv",
    *,
    target: str = LOGISTICS_TARGET,
) -> pd.DataFrame:
    """Logistics Vehicle Maintenance History: 目标 Maintenance_Required."""
    p = Path(path)
    if p.is_dir():
        p = p / file
    df = _read_csv(p)
    validate_columns(df, [target])
    return df


def _find_header_row(path: Path) -> int:
    """UCI 分发的文件在头部内嵌 GPL 许可证文本, 定位真正表头所在行 (0-based)."""
    with get_handle(path, "r", encoding="utf-8-sig", compression="infer", errors="replace") as source:
        for i, line in enumerate(source.handle):
            if is_aps_header(line):
                return i
    return 0


def load_aps_table(path: str | Path) -> pd.DataFrame:
    """仅读取指定的一张 APS 原始表，不访问其他划分。"""
    skiprows = _find_header_row(Path(path))
    table = _read_csv(path, skiprows=skiprows, na_values=["na"])
    validate_columns(table, ["class"])
    if table.empty:
        raise ValueError("APS 数据表没有样本")
    return table


def load_scania_aps(
    train_path: str | Path, test_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scania APS 官方训练和测试表，含 170 个输入字段和 class 标签。"""
    train = load_aps_table(train_path)
    test = load_aps_table(test_path)
    if set(train.columns) != set(test.columns):
        raise ValueError("APS 训练和测试表字段不一致")
    return train, test


def load_cmapss(dir_path: str | Path, subset: str = "FD001") -> dict[str, pd.DataFrame]:
    """C-MAPSS 子集: 返回 train/test/rul, 列名标准化 (unit/cycle/settings/s1..s21)."""
    dir_path = Path(dir_path)
    cols = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]

    def read_matrix(prefix: str, columns: list[str]) -> pd.DataFrame:
        with (dir_path / f"{prefix}_{subset}.txt").open("rb") as source:
            # 空白分隔的矩阵不走 CSV 预检，避免解析器把损坏数值截断为有效前缀。
            if any(b"\x00" in block for block in iter(lambda: source.read(1 << 20), b"")):
                raise ValueError(f"C-MAPSS {prefix} 文件包含 NUL 字符")
            source.seek(0)
            frame = pd.read_csv(source, sep=r"\s+", header=None)
        if len(frame.columns) != len(columns) or frame.isna().any().any():
            raise ValueError(f"C-MAPSS {prefix} 文件列数不符或存在缺失字段")
        if any(
            not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t)
            for t in frame.dtypes
        ) or not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"C-MAPSS {prefix} 文件包含非数值或非有限字段")
        frame.columns = pd.Index(columns)
        return frame

    train = read_matrix("train", cols)
    test = read_matrix("test", cols)
    rul = read_matrix("RUL", ["rul"])
    for name, frame in (("train", train), ("test", test)):
        keys = frame[["unit", "cycle"]].to_numpy(dtype=float)
        if (keys < 0).any() or (keys != np.floor(keys)).any():
            raise ValueError(f"C-MAPSS {name} 机组编号与周期必须是非负整数")
        if (frame.groupby("unit", sort=False)["cycle"].diff() <= 0).any():
            raise ValueError(f"C-MAPSS {name} 同一机组的周期必须严格递增")
    if len(rul) != test["unit"].nunique():
        raise ValueError("C-MAPSS 剩余寿命行数与测试机组数不匹配")
    if (rul["rul"] < 0).any():
        raise ValueError("C-MAPSS 剩余寿命不能为负")
    if (rul["rul"] % 1 != 0).any():
        raise ValueError("C-MAPSS 剩余寿命必须是整数周期")
    return {"train": train, "test": test, "rul": rul}


def _ved_temperature(frame: pd.DataFrame) -> pd.DataFrame:
    """合并两种摄氏温度列名，只允许缺失互补或相同读数。"""
    if not frame.columns.is_unique:
        raise ValueError("VED 原始数据包含重名列")
    column, alias = "OAT[DegC]", "Outside Air Temperature[DegC]"
    if alias not in frame:
        return frame
    if column not in frame:
        return frame.rename(columns={alias: column})
    main, other = frame[column], frame[alias]
    if (main.notna() & other.notna() & main.ne(other)).any():
        raise ValueError("VED 的 OAT 与 Outside Air Temperature 温度读数冲突")
    result = frame.drop(columns=alias)
    result[column] = main.fillna(other)
    return result


def _week_number(name: str) -> int | None:
    matched = re.fullmatch(r"VED_(\d+)_week\.csv", name)
    return int(matched[1]) if matched else None


def validate_ved_week_names(names: Iterable[str]) -> None:
    """相同文件名可跨分卷出现，不同文件名不能代表同一数字周号。"""
    seen: dict[int, str] = {}
    for name in names:
        number = _week_number(name)
        if number is not None and seen.setdefault(number, name) != name:
            raise ValueError(f"VED 周号冲突: {seen[number]} 与 {name}")


def load_ved_dynamic(dynamic_dir: str | Path, weeks: int | None = None) -> pd.DataFrame:
    """拼接 VED 解压后的周级 CSV (weeks 限制读取周数, 便于快速验证)."""
    def week_order(path: Path) -> tuple[bool, int, str]:
        number = _week_number(path.name)
        return number is None, number or 0, path.name

    files = sorted(Path(dynamic_dir).glob("VED_*_week.csv"), key=week_order)
    validate_ved_week_names(path.name for path in files)
    if weeks is not None:
        if isinstance(weeks, bool) or not isinstance(weeks, int) or weeks < 1:
            raise ValueError("读取周数必须为正整数")
        files = files[:weeks]
    if not files:
        raise FileNotFoundError(f"{dynamic_dir} 下未找到周级 CSV, 请先运行 scripts/extract_ved.py")
    frames = []
    for path in files:
        frame = _ved_temperature(_read_csv(path, dtype=VED_DTYPES))
        validate_columns(frame, ["VehId", "Trip", "Timestamp(ms)", *VED_SIGNALS])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


VED_SIGNALS = {
    "Vehicle Speed[km/h]": "speed_kmh",
    "Engine RPM[RPM]": "rpm",
    "Absolute Load[%]": "load",
    "OAT[DegC]": "ambient_temp",
}


def ved_trip_samples(ved: pd.DataFrame) -> pd.DataFrame:
    """统一 VED 周表字段和单位，时间保留到毫秒。"""
    ved = _ved_temperature(ved)
    validate_columns(ved, ["VehId", "Trip", "Timestamp(ms)", *VED_SIGNALS])
    for name in ("Timestamp(ms)", *VED_SIGNALS):
        require_real_input(ved[name], name)
    if ved["Timestamp(ms)"].isna().any() or ved["Vehicle Speed[km/h]"].isna().any():
        raise ValueError("时间和车速不能缺失")
    trips = ved[["VehId", "Trip", *VED_SIGNALS]].rename(columns=VED_SIGNALS)
    trips["t"] = ved["Timestamp(ms)"].astype(float) / 1000.0
    return trips


def load_ved_static(data_dir: str | Path) -> pd.DataFrame:
    """VED 静态车辆参数 (ICE&HEV + PHEV&EV 两个 xlsx 合并)."""
    data_dir = Path(data_dir)
    frames = [
        pd.read_excel(data_dir / "VED_Static_Data_ICE&HEV.xlsx"),
        pd.read_excel(data_dir / "VED_Static_Data_PHEV&EV.xlsx"),
    ]
    return pd.concat(frames, ignore_index=True)


def load_dataset(cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """按配置分发加载二分类数据集, 返回原始训练表及可选的官方测试表.

    已接入: vehicle_maintenance / logistics / scania_aps.
    cmapss 与 ved 为时序/行为数据, 由对应模块单独调用, 不走此入口.
    """
    official_test = None
    name = cfg.data.name
    if name == "vehicle_maintenance":
        df = load_vehicle_maintenance(cfg.data.path, target=cfg.data.get("target", VEHICLE_TARGET))
    elif name == "logistics":
        df = load_logistics(cfg.data.path, target=cfg.data.get("target", LOGISTICS_TARGET))
    elif name == "scania_aps":
        df, official_test = load_scania_aps(cfg.data.train_path, cfg.data.test_path)
    else:
        raise NotImplementedError(f"数据集 {name} 未接入二分类流水线")
    log.info("dataset_loaded", name=name, rows=len(df), columns=len(df.columns))
    return df, official_test
