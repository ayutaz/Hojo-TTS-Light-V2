"""Interrupt + resume must reproduce the uninterrupted loss sequence exactly."""

from __future__ import annotations

import os
import signal
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from hojo_jp.train.checkpoint import CheckpointManager
from hojo_jp.train.hooks import EvalContext
from hojo_jp.train.trainer import Trainer

from .conftest import train_rows


def _losses(cfg: Any) -> list[float]:
    return [r["loss/total"] for r in train_rows(Path(cfg.run.output_dir) / "metrics.jsonl")]


@pytest.mark.parametrize(
    ("mode", "accum", "model_state"),
    [("fp32", 1, "trainable"), ("bf16", 2, "full"), ("fp16", 1, "trainable")],
)
def test_resume_reproduces_losses(
    make_config: Callable[..., Any], mode: str, accum: int, model_state: str
) -> None:
    extra: dict[str, Any] = {
        "precision": {"mode": mode},
        "optim": {"grad_accum_steps": accum},
        # The interrupted run stops at max_steps=3; keep the cosine horizon identical.
        "scheduler": {"warmup_steps": 2, "total_steps": 8},
        # 24 samples / bs 4 / accum -> epoch boundary is crossed during the run.
        "run": {"max_steps": 8},
    }
    full_cfg = make_config("full", **extra)
    Trainer(full_cfg).fit()
    expected = _losses(full_cfg)
    assert len(expected) == 8

    ckpt = {"every": 0, "save_at_end": True, "resume": "auto", "model_state": model_state}
    part_cfg = make_config("part", checkpoint=ckpt, **{**extra, "run": {"max_steps": 3}})
    assert Trainer(part_cfg).fit().status == "completed"
    resumed_cfg = make_config("part", checkpoint=ckpt, **extra)
    tr = Trainer(resumed_cfg)
    assert tr.step == 3
    tr.fit()
    assert _losses(resumed_cfg) == expected


def test_checkpoint_contents(make_config: Callable[..., Any]) -> None:
    cfg = make_config(checkpoint={"every": 2, "keep_last": 2, "save_at_end": True})
    Trainer(cfg).fit()
    mgr = CheckpointManager(Path(cfg.run.output_dir) / "checkpoints", keep_last=2)
    assert [s for s, _ in mgr.list()] == [4, 6]
    latest = mgr.latest()
    assert latest is not None
    state = mgr.load(latest)
    for key in (
        "model",
        "model_state_mode",
        "optimizer",
        "scheduler",
        "scaler",
        "rng",
        "step",
        "data",
        "counters",
        "config",
        "git",
    ):
        assert key in state, key
    assert state["step"] == 6
    assert state["config"]["run"]["max_steps"] == 6
    assert set(state["git"]) == {"commit", "dirty"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_sigterm_saves_and_resumes(make_config: Callable[..., Any]) -> None:
    full_cfg = make_config("full")
    Trainer(full_cfg).fit()
    expected = _losses(full_cfg)

    def kill_at_3(ctx: EvalContext) -> None:
        if ctx.step == 3:
            os.kill(os.getpid(), signal.SIGTERM)

    ckpt = {"every": 0, "save_at_end": False, "resume": "auto"}
    cfg = make_config("sig", checkpoint=ckpt, eval={"every": 1, "at_end": False})
    previous = signal.getsignal(signal.SIGTERM)
    result = Trainer(cfg, eval_hooks=[kill_at_3]).fit()
    assert signal.getsignal(signal.SIGTERM) == previous
    assert result.status == "preempted" and result.step == 3
    assert result.last_checkpoint is not None and result.last_checkpoint.is_file()

    resumed = Trainer(make_config("sig", checkpoint=ckpt))
    assert resumed.step == 3
    assert resumed.fit().status == "completed"
    assert _losses(cfg) == expected


def test_resume_explicit_path_and_none(make_config: Callable[..., Any]) -> None:
    ckpt: dict[str, Any] = {"every": 0, "save_at_end": True, "resume": "auto"}
    cfg = make_config("a", checkpoint=ckpt, run={"max_steps": 2})
    first = Trainer(cfg).fit()
    assert first.last_checkpoint is not None
    other = make_config(
        "b", checkpoint={**ckpt, "resume": str(first.last_checkpoint)}, run={"max_steps": 4}
    )
    assert Trainer(other).step == 2
    fresh = make_config("a", checkpoint={**ckpt, "resume": "none"}, run={"max_steps": 4})
    assert Trainer(fresh).step == 0
    torch.manual_seed(0)  # keep global RNG tidy for other tests
