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
    joint = actions.add_parser("joint-review", help="单独授权后，冻结 A2 和 B1 共同报警并复评")
    joint.add_argument("--boost-run", type=Path, required=True)
    joint.add_argument("--device", choices=("cpu", "cuda"), required=True)
    joint.add_argument("--official", action="store_true", required=True, help="显式使用官方评估表")
    misses = actions.add_parser("misses", help="只读比较历史四组共同漏报与提升树结果")
    misses.add_argument("--reference-run", required=True, type=Path)
    misses.add_argument("--boost-run", required=True, type=Path)
    misses.add_argument(
        "--profile", action="store_true", help="核对训练表并分析共同漏报的折外直方图形状"
    )
    check = actions.add_parser("preflight", help="只读核验训练数据、划分和剩余工作量")
    check.add_argument("--resume", type=Path, metavar="RUN_DIR", help="核验已有归档")
    development = actions.add_parser("compare", help="仅用训练文件比较 A0、A1、A2")
    development.add_argument("--resume", type=Path, metavar="RUN_DIR", help="已有运行的目录")
    official = actions.add_parser("reevaluate", help="用冻结方案进行官方复评")
    official.add_argument("--run-dir", required=True, type=Path, help="完整的对照实验目录")
    official.add_argument("--candidate", required=True, choices=["A0", "A1", "A2", "A3"])
    for command in (check, development, official):
        command.add_argument("--include-a3", action="store_true", help="启用含 A3 的四组实验协议")
    for command in (check, development):
        command.add_argument(
            "--boost", action="store_true", help="运行 A0、A2、B0、B1 梯度提升对照"
        )
        command.add_argument("--device", choices=("cpu", "cuda"), help="仅指定提升树拟合设备")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT / "src"))
    if args.action == "misses":
        from smart_maintenance.experiments.aps_diagnostics import compare_misses

        train_path = None
        if args.profile:
            from smart_maintenance.experiments.aps_ablation import load_experiment_config

            train_path = Path(load_experiment_config(ROOT).data.train_path)
        print(
            json.dumps(
                compare_misses(args.reference_run, args.boost_run, train_path=train_path),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return

    from smart_maintenance.experiments.aps_ablation import (
        compare,
        load_experiment_config,
        preflight,
        reevaluate,
    )

    cfg = load_experiment_config(ROOT)
    if args.action == "joint-review":
        from smart_maintenance.experiments.aps_joint import joint_review

        cfg.ablation.boost = True
        cfg.ablation.boost_device = args.device
        output = joint_review(cfg, args.boost_run)
        print(f"Official joint reassessment: {output / 'official.json'}")
        return
    if args.include_a3:
        cfg.ablation.include_a3 = True
    if getattr(args, "boost", False):
        cfg.ablation.boost = True
    if getattr(args, "device", None):
        if not cfg.ablation.boost:
            parser.error("--device 仅用于 --boost")
        cfg.ablation.boost_device = args.device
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
