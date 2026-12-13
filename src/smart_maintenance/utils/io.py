"""产物持久化工具: 模型/指标/配置的统一保存与加载."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib


@contextmanager
def atomic_output(path: Path | str) -> Iterator[Path]:
    """在目标目录写临时文件，调用方成功关闭文件后再替换目标。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先关闭句柄，允许 Windows 上的 joblib 和 pandas 重新打开文件。
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_artifact(obj: Any, path: Path | str) -> None:
    """保存任意 Python 对象为 joblib 文件, 自动创建父目录."""
    with atomic_output(path) as temporary:
        joblib.dump(obj, temporary)


def load_artifact(path: Path | str) -> Any:
    """仅加载来源可信的本地 joblib 产物。"""
    return joblib.load(Path(path))


def save_json(obj: Any, path: Path | str) -> None:
    """保存 JSON (中文不转义, 便于人工查看)."""
    with atomic_output(path) as temporary, temporary.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def load_json(path: Path | str) -> Any:
    """加载 JSON 文件."""
    with open(Path(path), encoding="utf-8") as f:
        return json.load(f)
