"""产物持久化工具: 模型/指标/配置的统一保存与加载."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib


def is_aps_header(line: str) -> bool:
    """识别许可文本后的标签字段，不要求 class 一定位于首列。"""
    if "," not in line or "class" not in line:
        return False
    return any(name.strip() == "class" for name in next(csv.reader([line])))


def validated_csv_header(
    lines: Iterable[str],
    *,
    required_label: str | None = None,
    check_labels: Callable[[set[str]], None] | None = None,
) -> list[str]:
    """在表格解析器推断索引前核对逻辑记录，支持带逗号或换行的引号字段。"""
    def checked_lines() -> Iterator[str]:
        # C 解析器可能在 NUL 处截断字段，例如把损坏的标签 1\0x 当作 1。
        for number, line in enumerate(lines, 1):
            if "\x00" in line:
                raise ValueError(f"CSV 第 {number} 行包含 NUL 字符")
            yield line

    reader = csv.reader(checked_lines(), strict=True)
    try:
        header = [name.strip() for name in next((row for row in reader if row), [])]
        if not header or not all(header):
            raise ValueError("数据表头存在空字段名")
        if len(set(header)) != len(header):
            raise ValueError("数据表头包含重复字段")
        label = header.index(required_label) if required_label is not None else None
        labels: set[str] = set()
        seen = False
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"CSV 数据列数与表头不一致，第 {reader.line_num} 行应有 "
                    f"{len(header)} 列，实际 {len(row)} 列"
                )
            if label is not None:
                value = row[label].strip()
                if not value:
                    raise ValueError(f"CSV 第 {reader.line_num} 行缺少标签")
                if check_labels is not None:
                    labels.add(value)
            seen = True
        if label is not None and not seen:
            raise ValueError("CSV 缺少带标签的数据行")
        if check_labels is not None:
            if label is None:
                raise ValueError("校验标签时必须指定标签字段")
            check_labels(labels)
    except csv.Error as exc:
        raise ValueError(f"CSV 第 {reader.line_num} 行格式无效") from exc
    return header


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
