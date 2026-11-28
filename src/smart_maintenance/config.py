"""Hydra 配置加载工具."""

from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

_PACKAGE = Path(__file__).resolve().parent
CONFIG_DIR = _PACKAGE / "configs"
if not CONFIG_DIR.is_dir():
    CONFIG_DIR = _PACKAGE.parents[1] / "configs"  # editable 源码布局


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """加载 configs/config.yaml, 支持命令行式覆写 (如 ``data=logistics``)."""
    with initialize_config_dir(version_base="1.3", config_dir=str(CONFIG_DIR)):
        return compose(config_name="config", overrides=overrides or [])
