"""各数据集加载器: 统一读入 + 必需列校验 + parquet 缓存."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from smart_maintenance.utils.logging import get_logger

log = get_logger(__name__)

CACHE_DIR = Path("data/.cache")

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


def load_vehicle_maintenance(path: str | Path) -> pd.DataFrame:
    """Kaggle Vehicle Maintenance Data: 20 列, 目标 Need_Maintenance."""
    df = pd.read_csv(path)
    validate_columns(df, ["Need_Maintenance"])
    return df


def load_logistics(
    path: str | Path, file: str = "logistics_dataset_with_maintenance_required.csv"
) -> pd.DataFrame:
    """Logistics Vehicle Maintenance History: 目标 Maintenance_Required."""
    p = Path(path)
    if p.is_dir():
        p = p / file
    df = pd.read_csv(p, low_memory=False)
    validate_columns(df, ["Maintenance_Required"])
    return df


def _find_header_row(path: Path) -> int:
    """UCI 分发的文件在头部内嵌 GPL 许可证文本, 定位真正表头所在行 (0-based)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("class,"):
                return i
    return 0


def load_scania_aps(
    train_path: str | Path, test_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scania APS: 171 维传感器 + class 标签 (缺失值以 'na' 表示)."""
    train = pd.read_csv(
        train_path, skiprows=_find_header_row(Path(train_path)), na_values=["na"]
    )
    test = pd.read_csv(
        test_path, skiprows=_find_header_row(Path(test_path)), na_values=["na"]
    )
    validate_columns(train, ["class"])
    validate_columns(test, ["class"])
    return train, test


def load_cmapss(dir_path: str | Path, subset: str = "FD001") -> dict[str, pd.DataFrame]:
    """C-MAPSS 子集: 返回 train/test/rul, 列名标准化 (unit/cycle/settings/s1..s21)."""
    dir_path = Path(dir_path)
    cols = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]
    train = pd.read_csv(dir_path / f"train_{subset}.txt", sep=r"\s+", header=None, names=cols)
    test = pd.read_csv(dir_path / f"test_{subset}.txt", sep=r"\s+", header=None, names=cols)
    rul = pd.read_csv(dir_path / f"RUL_{subset}.txt", sep=r"\s+", header=None, names=["rul"])
    return {"train": train, "test": test, "rul": rul}


def load_ved_dynamic(dynamic_dir: str | Path, weeks: int | None = None) -> pd.DataFrame:
    """拼接 VED 解压后的周级 CSV (weeks 限制读取周数, 便于快速验证)."""
    files = sorted(Path(dynamic_dir).glob("VED_*_week.csv"))
    if weeks:
        files = files[:weeks]
    if not files:
        raise FileNotFoundError(f"{dynamic_dir} 下未找到周级 CSV, 请先运行 scripts/extract_ved.py")
    frames = [pd.read_csv(f, dtype=VED_DTYPES) for f in files]
    return pd.concat(frames, ignore_index=True)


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
        df = load_vehicle_maintenance(cfg.data.path)
    elif name == "logistics":
        df = load_logistics(cfg.data.path)
    elif name == "scania_aps":
        df, official_test = load_scania_aps(cfg.data.train_path, cfg.data.test_path)
    else:
        raise NotImplementedError(f"数据集 {name} 未接入二分类流水线")
    log.info("dataset_loaded", name=name, rows=len(df), columns=len(df.columns))
    return df, official_test
