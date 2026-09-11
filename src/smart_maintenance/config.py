"""Hydra 配置加载工具."""

from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

# configs/ 位于项目根目录 (src/smart_maintenance/config.py -> 上溯两级)
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """加载 configs/config.yaml, 支持命令行式覆写 (如 ``data=logistics``)."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides or [])
