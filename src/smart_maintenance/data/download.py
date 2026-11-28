"""数据集下载与解压: scripts/download_data.py 与 CLI 共用的数据获取入口.

- Kaggle 数据集: 优先 kaggle API (import kaggle, 需 ~/.kaggle/kaggle.json),
  未配置凭证时自动回退 kagglehub (公共数据集免凭证).
- 外网下载统一走本机加速代理 127.0.0.1:7897, 可用环境变量 PROXY 覆盖.
"""

from __future__ import annotations

import os
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]  # 项目根目录
DATA_DIR = ROOT / "data"
PROXY = os.environ.get("PROXY", "http://127.0.0.1:7897")

# Kaggle 数据集: 名称 -> handle
KAGGLE_DATASETS = {
    "nasa-cmapss": "fareselgohary003/nasa-cmapss-turbofan-engine-rul-dataset",
    "logistics-vehicle-maintenance": "datasetengineer/logistics-vehicle-maintenance-history-dataset",
    "vehicle-maintenance-data": "chavindudulaj/vehicle-maintenance-data",
}

# 直链数据集: 名称 -> (url, 保存文件名)
DIRECT_FILES = {
    "scania-aps": (
        "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip",
        "aps_failure.zip",
    ),
}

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


def download_file(url: str, dest: Path, timeout: int = 600) -> None:
    """带代理与进度显示的直链下载, 目标已存在且非空则跳过."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} 已存在")
        return
    print(f"  [get] {url}")
    handlers = []
    if PROXY:
        handlers.append(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
    opener = urllib.request.build_opener(*handlers)
    done = 0
    with opener.open(url, timeout=timeout) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        step = total // 10 + 1
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total and done % step < (1 << 20):
                print(
                    f"  {done / 2**20:.0f}/{total / 2**20:.0f} MB ({done * 100 // total}%)",
                    flush=True,
                )
    print(f"  [ok] {dest.name} {done / 2**20:.1f} MB")


def unzip_file(zip_path: Path, dest_dir: Path) -> None:
    print(f"  [unzip] {zip_path.name} -> {dest_dir.name}/")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)


def download_kaggle(handle: str, dest_dir: Path) -> None:
    """优先 kaggle API, 无凭证时回退 kagglehub 免凭证下载."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        import kaggle  # import 时自动 authenticate(), 无凭证抛 OSError

        kaggle.api.dataset_download_files(handle, path=str(dest_dir), unzip=True)
        print(f"  [ok] kaggle API 下载完成 -> {dest_dir.name}/")
        return
    except OSError as e:
        print(f"  [warn] Kaggle API 不可用 ({type(e).__name__}), 回退 kagglehub 免凭证下载")
    import kagglehub

    kagglehub.dataset_download(handle, path=str(dest_dir))
    print(f"  [ok] kagglehub 下载完成 -> {dest_dir.name}/")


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
    # Git 的错误输出可能包含代理地址；由调用方报告失败类型。
    subprocess.run(cmd, check=True, env=env, stderr=subprocess.DEVNULL)
    print(f"  [ok] {name} 克隆完成 -> {dest_dir.name}/")


def extract_ved(data_dir: Path | None = None) -> None:
    """解压 VED 动态数据分卷 7z 到 data/VED/DynamicData/ (约 2.8GB)."""
    data_dir = Path(data_dir) if data_dir else DATA_DIR / "VED" / "Data"
    parts = sorted(data_dir.glob("VED_DynamicData_Part*.7z"))
    if not parts:
        print("  [skip] 未找到 VED 分卷文件, 跳过解压")
        return
    out_dir = data_dir.parent / "DynamicData"
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"  [skip] VED 已解压: {out_dir}")
        return
    import py7zr

    out_dir.mkdir(parents=True, exist_ok=True)
    for part in parts:
        print(f"  [un7z] {part.name}")
        try:
            with py7zr.SevenZipFile(part) as zf:
                zf.extractall(out_dir)
        except Exception as e:
            print(f"  [warn] {part.name} 解压失败: {e}")
            print("  [info] 若为分卷需合并, 请用 7-Zip 手动对 Part1 解压")


def download_all(only: list[str] | None = None, skip: list[str] | None = None) -> list[str]:
    """下载全部可自动化数据集, 返回失败条目列表."""
    _set_proxy_env()
    only_set = set(only or [])
    skip_set = set(skip or [])
    DATA_DIR.mkdir(exist_ok=True)
    print(f"数据目录: {DATA_DIR} | 代理: {_proxy_endpoint(PROXY)}")
    failed: list[str] = []

    for name, (url, fname) in DIRECT_FILES.items():
        if (only_set and name not in only_set) or name in skip_set:
            continue
        print(f"\n== {name} (直链) ==")
        try:
            zip_path = DATA_DIR / name / fname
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
            download_kaggle(handle, DATA_DIR / name)
        except Exception as e:
            print(f"  [fail] {name}: {type(e).__name__}")
            failed.append(name)

    for name, url in GIT_DATASETS.items():
        if (only_set and name not in only_set) or name in skip_set:
            continue
        print(f"\n== {name} (git) ==")
        try:
            clone_git(name, url, DATA_DIR / name)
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
    download_all()
