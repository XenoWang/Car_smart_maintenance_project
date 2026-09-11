"""数据下载入口 (等价于 `smart-maintenance data`).

用法:
    python scripts/download_data.py               # 下载全部可自动化数据集
    python scripts/download_data.py --only nasa-cmapss

前提: 已执行 pip install -e ".[dev,notebook,download]"
"""
from __future__ import annotations

import sys

from smart_maintenance.data.download import download_all


def main() -> None:
    only, skip = None, None
    args = sys.argv[1:]
    if "--only" in args:
        only = args[args.index("--only") + 1].split(",")
    if "--skip" in args:
        skip = args[args.index("--skip") + 1].split(",")
    download_all(only=only, skip=skip)


if __name__ == "__main__":
    main()
