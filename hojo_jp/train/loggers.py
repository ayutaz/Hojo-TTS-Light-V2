"""Metric sinks: JSONL (always on rank 0), TensorBoard (if installed), wandb (opt-in)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

Scalar = float | int | str | bool | None


class MetricLogger(Protocol):
    def log(self, metrics: Mapping[str, Scalar], step: int, kind: str) -> None: ...

    def close(self) -> None: ...


def _json_safe(v: Scalar) -> Scalar:
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)  # "nan" / "inf": keeps the JSONL strictly valid
    return v


class JsonlLogger:
    """One JSON object per line: ``{"kind": "train"|"eval"|"event", "step": n, "time": t, ...}``.

    Appends, so a resumed run continues the same file.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")  # noqa: SIM115

    def log(self, metrics: Mapping[str, Scalar], step: int, kind: str) -> None:
        row: dict[str, Scalar] = {"kind": kind, "step": step, "time": time.time()}
        row.update({k: _json_safe(v) for k, v in metrics.items()})
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


class TensorBoardLogger:
    def __init__(self, log_dir: str | Path) -> None:
        from torch.utils.tensorboard import SummaryWriter

        self._w = SummaryWriter(log_dir=str(log_dir))

    def log(self, metrics: Mapping[str, Scalar], step: int, kind: str) -> None:
        for k, v in metrics.items():
            if isinstance(v, bool) or not isinstance(v, int | float):
                continue
            tag = k if kind == "train" or k.startswith(f"{kind}/") else f"{kind}/{k}"
            self._w.add_scalar(tag, v, step)
        self._w.flush()

    def close(self) -> None:
        self._w.close()


class WandbLogger:
    def __init__(self, project: str, name: str | None, config: Mapping[str, Any], run_dir: Path):
        import wandb

        self._wandb = wandb
        self._run = wandb.init(
            project=project, name=name, config=dict(config), dir=str(run_dir), resume="allow"
        )

    def log(self, metrics: Mapping[str, Scalar], step: int, kind: str) -> None:
        data = {k: v for k, v in metrics.items() if isinstance(v, int | float)}
        if kind == "event":
            return
        self._run.log(data, step=step)

    def close(self) -> None:
        self._run.finish()


class MultiLogger:
    def __init__(self, sinks: list[MetricLogger]) -> None:
        self.sinks = sinks

    def log(self, metrics: Mapping[str, Scalar], step: int, kind: str = "train") -> None:
        for s in self.sinks:
            s.log(metrics, step, kind)

    def close(self) -> None:
        for s in self.sinks:
            s.close()


def build_loggers(
    output_dir: Path,
    *,
    jsonl: bool,
    tensorboard: bool,
    wandb: bool,
    wandb_project: str,
    wandb_run_name: str | None,
    config: Mapping[str, Any],
    enabled: bool,
) -> MultiLogger:
    if not enabled:
        return MultiLogger([])
    sinks: list[MetricLogger] = []
    if jsonl:
        sinks.append(JsonlLogger(output_dir / "metrics.jsonl"))
    if tensorboard:
        try:
            sinks.append(TensorBoardLogger(output_dir / "tensorboard"))
        except ImportError:
            logger.info("tensorboard is not installed; TensorBoard logging disabled")
    if wandb:
        try:
            sinks.append(WandbLogger(wandb_project, wandb_run_name, config, output_dir))
        except Exception as exc:  # wandb is optional; never kill training for it
            logger.warning("wandb disabled: {}", exc)
    return MultiLogger(sinks)
