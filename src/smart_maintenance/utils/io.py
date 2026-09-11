"""产物持久化工具: 模型/指标/配置的统一保存与加载."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


def save_artifact(obj: Any, path: Path | str) -> None:
    """保存任意 Python 对象为 joblib 文件, 自动创建父目录."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_artifact(path: Path | str) -> Any:
    """加载 joblib 产物."""
    return joblib.load(Path(path))


def save_json(obj: Any, path: Path | str) -> None:
    """保存 JSON (中文不转义, 便于人工查看)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path | str) -> Any:
    """加载 JSON 文件."""
    with open(Path(path), encoding="utf-8") as f:
        return json.load(f)
