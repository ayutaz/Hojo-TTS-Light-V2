"""Shared fixtures for the training-loop tests (CPU only, dummy model, no downloads)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from hojo_jp.train.config import TrainConfig, config_from_dict

DUMMY_MODEL = "hojo_jp.train.dummy:build_dummy_model"
DUMMY_LOSS = "hojo_jp.train.dummy:DummyTtsLoss"
DUMMY_DATA = "hojo_jp.train.dummy:build_dummy_data"


def deep_update(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def base_config_dict(output_dir: Path) -> dict[str, Any]:
    return {
        "device": "cpu",
        "run": {"output_dir": str(output_dir), "seed": 7, "max_steps": 6, "log_every": 1},
        "model": {"target": DUMMY_MODEL, "kwargs": {"dropout": 0.1}},
        "loss": {"target": DUMMY_LOSS, "kwargs": {}},
        "data": {"target": DUMMY_DATA, "kwargs": {"num_samples": 24}, "batch_size": 4},
        "optim": {"lr": 1e-2, "grad_clip": 1.0},
        "scheduler": {"warmup_steps": 2},
        "precision": {"mode": "fp32"},
        "checkpoint": {"every": 0, "keep_last": 2, "save_at_end": False, "resume": "none"},
        "log": {"tensorboard": False},
    }


@pytest.fixture
def make_config(tmp_path: Path) -> Callable[..., TrainConfig]:
    def _make(sub: str = "run", **extra: Any) -> TrainConfig:
        return config_from_dict(deep_update(base_config_dict(tmp_path / sub), extra))

    return _make


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train_rows(path: Path) -> list[dict[str, Any]]:
    """Per-step training rows (excludes eval / event rows)."""
    return [r for r in read_jsonl(path) if r.get("kind") == "train"]
