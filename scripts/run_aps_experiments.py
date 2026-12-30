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
    joint = actions.add_parser(
        "joint-review", allow_abbrev=False, help="单独授权后，冻结 A2 和 B1 共同报警并复评"
    )
    joint.add_argument("--boost-run", type=Path, required=True)
    joint.add_argument("--device", choices=("cpu", "cuda"), required=True)
    joint.add_argument("--official", action="store_true", required=True, help="显式使用官方评估表")
    misses = actions.add_parser("misses", help="只读比较历史四组共同漏报与提升树结果")
    misses.add_argument("--reference-run", required=True, type=Path)
    misses.add_argument("--boost-run", required=True, type=Path)
    misses.add_argument("--b2-run", type=Path, help="追加核对 B2 对已固定困难样本的检出情况")
    misses.add_argument("--b3-run", type=Path, help="追加核对 B3 对已固定困难样本的检出情况")
    misses.add_argument("--b4-run", type=Path, help="核对 B4 和 N1 两组独立实验的漏报去向")
    misses.add_argument(
        "--neighbors", action="store_true", help="仅用训练表分析历史困难样本的折外邻域"
    )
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
        mode = command.add_mutually_exclusive_group()
        mode.add_argument(
            "--b4", action="store_true", help="同折比较 A0、A2、B1、B2、B3、B4 和独立邻域组 N1"
        )
        mode.add_argument("--b3", action="store_true", help="比较 A0、A2、B1、B2、B3 分层多原型")
        mode.add_argument(
            "--b2", action="store_true", help="训练集对照 A0、A2、B1 和交叉拟合距离特征 B2"
        )
        mode.add_argument("--boost", action="store_true", help="运行 A0、A2、B0、B1 梯度提升对照")
        command.add_argument("--device", choices=("cpu", "cuda"), help="仅指定提升树拟合设备")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(ROOT / "src"))
    if args.action == "misses":
        from smart_maintenance.experiments.aps_diagnostics import compare_misses

        train_path = test_path = None
        if args.profile or args.neighbors:
            from smart_maintenance.experiments.aps_ablation import load_experiment_config

            data = load_experiment_config(ROOT).data
            train_path = Path(data.train_path)
            test_path = Path(data.test_path)
        print(
            json.dumps(
                compare_misses(
                    args.reference_run,
                    args.boost_run,
                    train_path=train_path,
                    test_path=test_path,
                    b2_run=args.b2_run,
                    b3_run=args.b3_run,
                    b4_run=args.b4_run,
                    neighbors=args.neighbors,
                ),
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
    if any(getattr(args, key, False) for key in ("b2", "b3", "b4")):
        from omegaconf import open_dict

        with open_dict(cfg.ablation):
            if args.b4:
                cfg.ablation.b4 = True
            elif args.b3:
                cfg.ablation.b3 = True
            else:
                cfg.ablation.b2 = True
        cfg.ablation.boost = True
    if getattr(args, "boost", False):
        cfg.ablation.boost = True
    if getattr(args, "device", None):
        if not cfg.ablation.boost:
            parser.error("--device 仅用于 --boost、--b2、--b3 或 --b4")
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
