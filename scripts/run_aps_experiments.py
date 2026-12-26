"""独立 APS 实验入口。compare 不使用官方测试样本，reevaluate 需另行授权。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scania APS 特征对照实验")
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("preflight", help="只读核验训练数据、划分和剩余工作量")
    check.add_argument("--resume", type=Path, metavar="RUN_DIR", help="核验已有归档")
    development = actions.add_parser("compare", help="仅用训练文件比较 A0、A1、A2")
    development.add_argument("--resume", type=Path, metavar="RUN_DIR", help="已有运行的目录")
    official = actions.add_parser("reevaluate", help="用冻结方案进行官方复评")
    official.add_argument("--run-dir", required=True, type=Path, help="完整的对照实验目录")
    official.add_argument("--candidate", required=True, choices=["A0", "A1", "A2", "A3"])
    for command in (check, development, official):
        command.add_argument("--include-a3", action="store_true", help="启用含 A3 的四组实验协议")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT / "src"))
    from smart_maintenance.experiments.aps_ablation import (
        compare,
        load_experiment_config,
        preflight,
        reevaluate,
    )

    cfg = load_experiment_config(ROOT)
    if args.include_a3:
        cfg.ablation.include_a3 = True
    if args.action == "preflight":
        print(json.dumps(preflight(cfg, args.resume), ensure_ascii=False, indent=2))
    elif args.action == "compare":
        output = compare(cfg, args.resume)
        print(f"Report: {output / 'report.md'}")
    else:
        output = reevaluate(cfg, args.run_dir, args.candidate)
        print(f"Official reassessment: {output / 'official.json'}")


if __name__ == "__main__":
    main()
