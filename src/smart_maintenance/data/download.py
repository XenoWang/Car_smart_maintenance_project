"""数据集下载与解压: scripts/download_data.py 与 CLI 共用的数据获取入口.

- Kaggle 数据集: 优先 kaggle API (import kaggle, 需 ~/.kaggle/kaggle.json),
  未配置凭证时自动回退 kagglehub (公共数据集免凭证).
- 外网下载统一走本机加速代理 127.0.0.1:7897, 可用环境变量 PROXY 覆盖.
"""

from __future__ import annotations

import filecmp
import inspect
import os
import re
import shutil
import subprocess
import urllib.request
import zipfile
import zlib
from collections.abc import Collection, Iterator
from contextlib import ExitStack, contextmanager
from io import TextIOWrapper
from itertools import chain
from pathlib import Path, PureWindowsPath
from stat import S_ISREG
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from smart_maintenance.utils.io import atomic_output, is_aps_header, validated_csv_header

DATA_DIR = Path("data")
PROXY = os.environ.get("PROXY", "http://127.0.0.1:7897")

# Kaggle 数据集: 名称 -> handle
KAGGLE_DATASETS = {
    "nasa-cmapss": "fareselgohary003/nasa-cmapss-turbofan-engine-rul-dataset",
    "logistics-vehicle-maintenance": "datasetengineer/logistics-vehicle-maintenance-history-dataset",
    "vehicle-maintenance-data": "chavindudulaj/vehicle-maintenance-data",
}

# 至少要能加载对应的默认数据集，不能仅凭目录存在判断成功。
KAGGLE_FILES = {
    "nasa-cmapss": tuple(
        f"{kind}_FD00{i}.txt" for i in range(1, 5) for kind in ("train", "test", "RUL")
    ),
    "logistics-vehicle-maintenance": ("logistics_dataset_with_maintenance_required.csv",),
    "vehicle-maintenance-data": ("vehicle_maintenance_data.csv",),
}

# 直链数据集: 名称 -> (url, 保存文件名)
DIRECT_FILES = {
    "scania-aps": (
        "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip",
        "aps_failure.zip",
    ),
}

APS_FILES = ("aps_failure_training_set.csv", "aps_failure_test_set.csv")
VED_PARTS = ("VED_DynamicData_Part1.7z", "VED_DynamicData_Part2.7z")

# Git 仓库数据集: 名称 -> 仓库地址
GIT_DATASETS = {
    "VED": "https://github.com/gsoh/VED.git",
}

# 需人工操作的说明 (官网协议/登录限制)
MANUAL_NOTES = [
    (
        "UAH-DriveSet",
        "官网勾选协议并填写邮箱后获取(虚拟机镜像, 体积巨大): "
        "http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/",
    ),
    (
        "KIT Automotive OBD-II",
        "RADAR4KIT 需注册登录后下载: "
        "https://www.radar-service.eu/radar/en/dataset/bCtGxdTklQlfQcAq",
    ),
]


def _proxy_endpoint(proxy: str) -> str:
    """日志只使用解析后的主机和显式端口，无法识别时隐藏原值。"""
    if not proxy:
        return "无"
    try:
        address = proxy if "://" in proxy or proxy.startswith("//") else f"//{proxy}"
        parsed = urlsplit(address)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return "（地址无效）"
    if not host or not re.fullmatch(r"[A-Za-z0-9.:-]+", host):
        return "（地址无效）"
    host = f"[{host}]" if ":" in host else host
    return host if port is None else f"{host}:{port}"


def _set_proxy_env() -> None:
    if not PROXY:
        return
    os.environ["http_proxy"] = PROXY
    os.environ["https_proxy"] = PROXY
    os.environ["no_proxy"] = "127.0.0.1,localhost"


@contextmanager
def _kaggle_proxy() -> Iterator[None]:
    previous = {k: os.environ.get(k) for k in ("http_proxy", "https_proxy", "no_proxy")}
    try:
        _set_proxy_env()
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _data_dir() -> Path:
    return Path(os.environ.get("SM_DATA_DIR", DATA_DIR))


def _check_binary_labels(labels: set[str]) -> None:
    """复用分类入口，纯数值列可含 0.0、1.0 等表示，混合列按文本处理。"""
    import pandas as pd

    from smart_maintenance.data.preprocessing import binarize_target

    values = pd.Series(list(labels), dtype="string")
    numeric = pd.to_numeric(values, errors="coerce")
    binarize_target(numeric if numeric.notna().all() else values)


def _duplicate_aps_split(archive: zipfile.ZipFile) -> bool:
    """仅在解压长度和 CRC 一致时逐块比较，防止相同划分覆盖已有数据。"""
    try:
        train, test = (archive.getinfo(name) for name in APS_FILES)
    except KeyError:
        return False
    if (train.file_size, train.CRC) != (test.file_size, test.CRC):
        return False
    with archive.open(train) as left, archive.open(test) as right:
        while block := left.read(1 << 20):
            if block != right.read(len(block)):
                return False
        return not right.read(1)


def _valid_download(path: Path, required: tuple[str, ...] = ()) -> bool:
    if not path.is_file() or not path.stat().st_size:
        return False
    if path.suffix.lower() != ".zip":
        return True
    try:
        with zipfile.ZipFile(path) as archive:
            files = [f for f in archive.infolist() if not f.is_dir()]
            names = {f.filename for f in files if f.file_size}
            if not files or len({f.filename for f in files}) != len(files):
                return False
            if (
                not names.issuperset(required)
                or _duplicate_aps_split(archive)
                or archive.testzip() is not None
            ):
                return False
            aps_columns: set[str] | None = None
            for name in required:
                if name not in APS_FILES:
                    continue
                with archive.open(name) as raw, TextIOWrapper(raw, encoding="utf-8-sig") as stream:
                    header = next((line for line in stream if is_aps_header(line)), None)
                    if header is None:
                        return False
                    columns = set(
                        validated_csv_header(
                            chain([header], stream),
                            required_label="class",
                            check_labels=_check_binary_labels,
                        )
                    )
                    if aps_columns is not None and columns != aps_columns:
                        return False
                    aps_columns = columns
            return True
    except (zipfile.BadZipFile, EOFError, zlib.error, ValueError):
        return False


def download_file(
    url: str, dest: Path, timeout: int = 600, *, required: tuple[str, ...] = ()
) -> None:
    """完整接收并检查 ZIP 后才替换目标，失败时保留已有文件。"""
    dest = Path(dest)
    if _valid_download(dest, required):
        print(f"  [skip] {dest.name} 已存在")
        return
    print(f"  [get] {url}")
    handlers = []
    if PROXY:
        handlers.append(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
    opener = urllib.request.build_opener(*handlers)
    done = 0
    with atomic_output(dest) as temporary:
        with opener.open(url, timeout=timeout) as resp, temporary.open("wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            step = total // 10 + 1
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and done % step < (1 << 20):
                    print(
                        f"  {done / 2**20:.0f}/{total / 2**20:.0f} MB ({done * 100 // total}%)",
                        flush=True,
                    )
        if (total and done != total) or not _valid_download(temporary, required):
            raise ValueError("下载长度不符或压缩包不完整")
    print(f"  [ok] {dest.name} {done / 2**20:.1f} MB")


def unzip_file(zip_path: Path, dest_dir: Path) -> None:
    print(f"  [unzip] {zip_path.name} -> {dest_dir.name}/")
    with zipfile.ZipFile(zip_path) as zf:
        if _duplicate_aps_split(zf):
            raise ValueError("APS 训练表和测试表内容完全相同，拒绝解压")
        targets: dict[Path, zipfile.ZipInfo] = {}
        root = dest_dir.resolve()
        archive_path = zip_path.resolve()
        for member in zf.infolist():
            if member.is_dir():
                continue
            relative = PureWindowsPath(member.filename)
            if relative.anchor or ".." in relative.parts or not relative.parts:
                raise ValueError("压缩包内文件路径无效")
            target = root.joinpath(*relative.parts)
            if (
                target.resolve() != target
                or not target.is_relative_to(root)
                or target == archive_path
                or target in targets
                or target.is_dir()
            ):
                raise ValueError("压缩包内文件路径无效")
            targets[target] = member
        # 全部路径核验通过后再写入，避免先发布部分文件才发现目录冲突。
        for target in targets:
            for parent in target.parents:
                if parent == root:
                    break
                if parent in targets or parent.is_file():
                    raise ValueError("压缩包中的目录与文件冲突")
        for target, member in targets.items():
            if _matches_member(target, member.file_size, member.CRC):
                continue
            with zf.open(member) as src, atomic_output(target) as temporary, temporary.open("wb") as f:
                shutil.copyfileobj(src, f)


def _has_files(directory: Path, names: tuple[str, ...]) -> bool:
    return bool(names) and all(
        (directory / name).is_file() and (directory / name).stat().st_size > 0 for name in names
    )


def _has_kaggle_data(directory: Path, names: tuple[str, ...]) -> bool:
    if not _has_files(directory, names):
        return False
    if names == KAGGLE_FILES["nasa-cmapss"]:
        from smart_maintenance.data.loaders import load_cmapss

        try:
            for subset in ("FD001", "FD002", "FD003", "FD004"):
                load_cmapss(directory, subset)
        except (ValueError, OSError):
            return False
    if names[0].endswith(".csv"):
        label = (
            "Need_Maintenance"
            if names == KAGGLE_FILES["vehicle-maintenance-data"]
            else "Maintenance_Required"
        )
        try:
            with (directory / names[0]).open(encoding="utf-8-sig", newline="") as stream:
                validated_csv_header(
                    stream, required_label=label, check_labels=_check_binary_labels
                )
        except ValueError:
            return False
    return True


def download_kaggle(handle: str, dest_dir: Path) -> None:
    """优先 kaggle API, 无凭证时回退 kagglehub 免凭证下载."""
    dest_dir = Path(dest_dir)
    required = KAGGLE_FILES.get(dest_dir.name, ())
    if _has_kaggle_data(dest_dir, required):
        print(f"  [skip] {dest_dir.name} 已存在")
        return
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    with _kaggle_proxy(), TemporaryDirectory(dir=dest_dir.parent) as tmp:
        source = Path(tmp) / "api"
        source.mkdir()
        provider = "kaggle API"
        try:
            import kaggle

            kaggle.api.dataset_download_files(handle, path=str(source), unzip=True)
        except (ImportError, OSError, SystemExit) as exc:
            print(f"  [warn] Kaggle API 不可用 ({type(exc).__name__}), 回退 kagglehub")
            import kagglehub

            provider = "kagglehub"
            if "output_dir" in inspect.signature(kagglehub.dataset_download).parameters:
                source = Path(kagglehub.dataset_download(handle, output_dir=str(Path(tmp) / "hub")))
            else:
                # 早期版本只返回缓存路径，path 参数是数据集内文件名。
                source = Path(kagglehub.dataset_download(handle))
        if required and not _has_kaggle_data(source, required):
            raise FileNotFoundError("下载结果缺少数据集必需文件")
        files = [path for path in source.rglob("*") if path.is_file()]
        if not files:
            raise FileNotFoundError("未取得数据文件")
        for file in files:
            with atomic_output(dest_dir / file.relative_to(source)) as temporary:
                shutil.copyfile(file, temporary)
    print(f"  [ok] {provider} 下载完成 -> {dest_dir.name}/")


def clone_git(name: str, url: str, dest_dir: Path) -> None:
    """通过代理 git clone 仓库, 已克隆则跳过."""
    dest_dir = Path(dest_dir)
    if (dest_dir / ".git").exists():
        print(f"  [skip] {name} 已克隆")
        return
    cmd = ["git", "clone", "--depth", "1", url, str(dest_dir)]
    env = None
    if PROXY:
        env = {**os.environ, "SM_DOWNLOAD_PROXY": PROXY}
        cmd[1:1] = ["--config-env=http.proxy=SM_DOWNLOAD_PROXY"]
    print(f"  [git] {url}")
    # Git 的错误输出可能包含代理地址，因此只由调用方报告失败类型。
    subprocess.run(cmd, check=True, env=env, stderr=subprocess.DEVNULL)
    print(f"  [ok] {name} 克隆完成 -> {dest_dir.name}/")


def _matches_member(path: Path, size: int, crc: int | None) -> bool:
    if not path.is_file() or path.stat().st_size != size or not size:
        return False
    if crc is None:
        return True
    checksum = 0
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            checksum = zlib.crc32(block, checksum)
    return checksum == crc


def _check_week_targets(directory: Path, names: Collection[str]) -> None:
    """整批排除目录、链接等冲突，避免后卷失败时仅更新了前卷。"""
    from smart_maintenance.data.loaders import validate_ved_week_names

    existing = (path.name for path in directory.glob("VED_*_week.csv"))
    validate_ved_week_names(chain(names, existing))
    for name in names:
        target = directory / name
        try:
            mode = target.lstat().st_mode
        except FileNotFoundError:
            continue
        if not S_ISREG(mode):
            raise ValueError(f"VED 周表目标冲突，已有路径不是普通文件: {name}")


def extract_ved(data_dir: Path | None = None) -> None:
    """解压 VED 动态数据分卷 7z 到 data/VED/DynamicData/ (约 2.8GB)."""
    data_dir = Path(data_dir) if data_dir else _data_dir() / "VED" / "Data"
    parts = [data_dir / name for name in VED_PARTS]
    if not all(part.is_file() for part in parts):
        raise FileNotFoundError("VED 动态数据需要 Part1 和 Part2 两个压缩包")
    out_dir = data_dir.parent / "DynamicData"
    import py7zr

    # 先收齐两卷目录。CRC 不同可以提前拒绝，相同时仍须核对实际内容。
    with ExitStack() as stack:
        volumes: list[tuple[py7zr.SevenZipFile, dict[str, tuple[int, int | None]]]] = []
        seen: dict[str, tuple[int, int | None]] = {}
        shared: set[str] = set()
        for part in parts:
            print(f"  [un7z] {part.name}")
            archive = stack.enter_context(py7zr.SevenZipFile(part))
            weeks: dict[str, tuple[int, int | None]] = {}
            for item in archive.list():
                name = item.filename
                if (
                    not re.fullmatch(r"VED_\d+_week\.csv", name)
                    or item.is_directory
                    or getattr(item, "is_symlink", False)
                ):
                    continue
                if name in weeks:
                    raise ValueError(f"{part.name} 内周表重名: {name}")
                size, crc = item.uncompressed, getattr(item, "crc32", None)
                if name in seen:
                    old_size, old_crc = seen[name]
                    if size != old_size or (None not in (crc, old_crc) and crc != old_crc):
                        raise ValueError(f"VED 分卷中的同名周表内容冲突: {name}")
                    shared.add(name)
                weeks[name] = seen[name] = (size, crc)
            if not weeks:
                raise ValueError(f"{part.name} 未包含周表")
            volumes.append((archive, weeks))

        out_dir.mkdir(parents=True, exist_ok=True)
        _check_week_targets(out_dir, seen)
        staged: dict[str, Path] = {}
        for archive, weeks in volumes:
            targets = [
                name
                for name, metadata in weeks.items()
                if name in shared or metadata[1] is None or not _matches_member(out_dir / name, *metadata)
            ]
            if not targets:
                continue
            folder = Path(stack.enter_context(TemporaryDirectory(dir=out_dir)))
            archive.extract(path=folder, targets=targets)
            for name in targets:
                source = folder / name
                if not _matches_member(source, *weeks[name]):
                    raise ValueError(f"{name} 解压不完整")
                if name in staged:
                    if not filecmp.cmp(staged[name], source, shallow=False):
                        raise ValueError(f"VED 分卷中的同名周表内容冲突: {name}")
                else:
                    staged[name] = source

        # 任何分卷不完整或内容冲突时都还没有替换旧周表。
        _check_week_targets(out_dir, seen)
        for name, source in staged.items():
            target = out_dir / name
            # 没有 CRC 时，等长不足以证明缓存可复用。
            if (
                (name in shared or seen[name][1] is None)
                and target.is_file()
                and filecmp.cmp(source, target, shallow=False)
            ):
                continue
            source.replace(target)


def download_all(only: list[str] | None = None, skip: list[str] | None = None) -> list[str]:
    """下载全部可自动化数据集, 返回失败条目列表."""
    only_set = set(only or [])
    skip_set = set(skip or [])
    unknown = (only_set | skip_set) - DIRECT_FILES.keys() - KAGGLE_DATASETS.keys() - GIT_DATASETS.keys()
    if unknown:
        raise ValueError(f"未知数据集: {sorted(unknown)}")
    data_dir = _data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"数据目录: {data_dir} | 代理: {_proxy_endpoint(PROXY)}")
    failed: list[str] = []

    for name, (url, fname) in DIRECT_FILES.items():
        if (only_set and name not in only_set) or name in skip_set:
            continue
        print(f"\n== {name} (直链) ==")
        try:
            zip_path = data_dir / name / fname
            if name == "scania-aps":
                download_file(url, zip_path, required=APS_FILES)
            else:
                download_file(url, zip_path)
            unzip_file(zip_path, zip_path.parent)
        except Exception as e:
            print(f"  [fail] {name}: {type(e).__name__}")
            failed.append(name)

    for name, handle in KAGGLE_DATASETS.items():
        if (only_set and name not in only_set) or name in skip_set:
            continue
        print(f"\n== {name} (kaggle: {handle}) ==")
        try:
            download_kaggle(handle, data_dir / name)
        except Exception as e:
            print(f"  [fail] {name}: {type(e).__name__}")
            failed.append(name)

    for name, url in GIT_DATASETS.items():
        if (only_set and name not in only_set) or name in skip_set:
            continue
        print(f"\n== {name} (git) ==")
        try:
            clone_git(name, url, data_dir / name)
            if name == "VED" and not _has_files(data_dir / name / "Data", VED_PARTS):
                raise FileNotFoundError("VED 仓库缺少动态数据压缩包")
        except subprocess.CalledProcessError as e:
            print(f"  [fail] {name}: git 返回 {e.returncode}")
            failed.append(name)
        except Exception as e:
            print(f"  [fail] {name}: {type(e).__name__}")
            failed.append(name)

    print("\n" + "=" * 56)
    print("下载失败的条目:", ", ".join(failed) if failed else "无")
    print("需人工下载:")
    for name, note in MANUAL_NOTES:
        print(f"  - {name}: {note}")
    return failed


if __name__ == "__main__":
    raise SystemExit(int(bool(download_all())))
