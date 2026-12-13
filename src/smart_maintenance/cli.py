"""命令行入口 (Typer).

用法:
    smart-maintenance data                          # 下载/解压数据
    smart-maintenance train                         # 训练 + 评估 + 保存产物
    smart-maintenance train -o data=scania_aps   # Hydra 覆写
    smart-maintenance recommend                     # 生成个性化周期对照表
    smart-maintenance evaluate                      # 查看分类基线报告
"""

from __future__ import annotations

import json

import typer

from smart_maintenance.config import load_config
from smart_maintenance.utils.logging import get_logger, setup_logging

app = typer.Typer(help="车辆智能保养周期推荐系统 CLI", no_args_is_help=True)

log = get_logger(__name__)

OverrideOption = typer.Option(
    None, "--override", "-o", help="Hydra 覆写, 可多次传入, 如 -o data=logistics"
)


@app.command()
def data() -> None:
    """下载缺失数据集并解压 VED 分卷."""
    from smart_maintenance.data.download import download_all, extract_ved

    failed = download_all()
    if "VED" not in failed:
        try:
            extract_ved()
        except Exception as exc:
            typer.echo(f"VED 解压失败 ({type(exc).__name__})", err=True)
            failed.append("VED")
    if failed:
        raise typer.Exit(code=1)


@app.command()
def train(overrides: list[str] | None = OverrideOption) -> None:
    """加载数据 → 清洗 → 训练 → 评估 → 保存产物."""
    from smart_maintenance.pipeline import run

    cfg = load_config(list(overrides or []))
    setup_logging(cfg.logging.level)
    run(cfg)


@app.command()
def evaluate(overrides: list[str] | None = OverrideOption) -> None:
    """查看指定数据集与实验的分类报告."""
    from smart_maintenance.pipeline import read_report

    cfg = load_config(list(overrides or []))
    setup_logging(cfg.logging.level)
    report = read_report(cfg)
    if not report["metrics_digest_verified"]:
        typer.echo("旧清单没有指标摘要，无法核对指标文件来源。", err=True)
    typer.echo(json.dumps(report, ensure_ascii=False))


@app.command()
def recommend(overrides: list[str] | None = OverrideOption) -> None:
    """按驾驶评分档位生成手写规则演示表，仅用于对照."""
    from smart_maintenance.pipeline import recommend

    cfg = load_config(list(overrides or []))
    setup_logging(cfg.logging.level)
    recommend(cfg)


if __name__ == "__main__":
    app()
