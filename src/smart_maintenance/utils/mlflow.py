"""MLflow 实验追踪封装.

tracking server 未启动时优雅降级为普通日志, 不阻塞训练流程
(保证 CI 与无 MLflow 环境下流水线可运行).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping

import mlflow

from smart_maintenance.utils.logging import get_logger

log = get_logger(__name__)

# 当前 run 是否可用 (由 start_run 维护)
_active = False


@contextlib.contextmanager
def start_run(experiment_name: str, tracking_uri: str, enabled: bool = True) -> Iterator[None]:
    """开启 MLflow run 上下文; 连接失败时降级并告警."""
    global _active
    _active = False
    run = None
    if enabled:
        try:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            run = mlflow.start_run()
            _active = True
            log.info("mlflow_run_started", experiment=experiment_name, run_id=run.info.run_id)
        except Exception as exc:
            log.warning("mlflow_unavailable", reason=str(exc))
    try:
        yield
    finally:
        if run is not None:
            with contextlib.suppress(Exception):
                run.__exit__(None, None, None)
        _active = False


def log_params(params: Mapping[str, object]) -> None:
    """记录超参 (run 未激活时静默跳过)."""
    if not _active:
        return
    with contextlib.suppress(Exception):
        mlflow.log_params(dict(params))


def log_metrics(metrics: Mapping[str, float]) -> None:
    """记录指标 (run 未激活时静默跳过)."""
    if not _active:
        return
    with contextlib.suppress(Exception):
        mlflow.log_metrics(dict(metrics))
