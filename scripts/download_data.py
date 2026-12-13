"""数据下载入口。VED 下载后需另运行 scripts/extract_ved.py。

用法:
    python scripts/download_data.py               # 下载全部可自动化数据集
    python scripts/download_data.py --only nasa-cmapss

前提: 已执行 pip install -e ".[dev,notebook,download]"
"""
from __future__ import annotations

import argparse

from smart_maintenance.data.download import download_all


def main() -> None:
    parser = argparse.ArgumentParser(description="下载项目数据集")
    parser.add_argument("--only", help="仅下载指定的数据集，名称以逗号分隔")
    parser.add_argument("--skip", help="跳过指定的数据集，名称以逗号分隔")
    args = parser.parse_args()
    only = args.only.split(",") if args.only is not None else None
    skip = args.skip.split(",") if args.skip is not None else None
    if download_all(only=only, skip=skip):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
