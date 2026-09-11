"""解压 VED 动态数据分卷 7z (约 2.8GB, 请预留磁盘空间).

用法:
    python scripts/extract_ved.py

前提: 已执行 pip install -e ".[dev,notebook,download]"
"""
from __future__ import annotations

from smart_maintenance.data.download import extract_ved


def main() -> None:
    extract_ved()


if __name__ == "__main__":
    main()
