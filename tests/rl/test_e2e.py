"""End to end on CPU: prompts -> rollouts -> rewards -> GROW loss -> Trainer steps -> resume.

Tiny real Qwen3 block + fake DiT / VAE decoder / ECAPA (``fakes.py``), mock reward ASR, the
real ``hojo_jp.train.Trainer`` (checkpoints, resume, logging) and ``hojo_jp.rl.cli``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from hojo_jp.rl.cli import build_trainer, main
from hojo_jp.train.checkpoint import CheckpointManager
from hojo_jp.train.config import config_from_dict
from hojo_jp.train.data import TrainData

from .test_data import tiny_dataset


def tiny_prompt_data(root: str) -> TrainData:
    from hojo_jp.rl.data import prompt_train_data

    return prompt_train_data(tiny_dataset(Path(root), budget_ratio=0.3, budget_extra=2))


def _config(tmp: Path, out: str, *, max_steps: int = 3, resume: str = "auto") -> dict[str, Any]:
    return {
        "device": "cpu",
        "run": {"output_dir": str(tmp / out), "seed": 7, "max_steps": max_steps, "log_every": 1},
        "model": {"target": "tests.rl.fakes:build_fake_policy", "kwargs": {"seed": 0}},
        "loss": {
            "target": "hojo_jp.rl.loss:StopAwareGrowLoss",
            "kwargs": {
                "beta_w2": 0.5,
                "lambda_stop": 1.0,
                "time_samples": 2,
                "reading_converter": None,
                "log_rollouts_every": 1,
                "rollout": {"group_size": 3, "stop_threshold": 0.4},
                "asr": {"backend": "callable", "fn": "tests.rl.fakes:length_asr"},
            },
        },
        "data": {
            "target": "tests.rl.test_e2e:tiny_prompt_data",
            "kwargs": {"root": str(tmp / "data")},
            "batch_size": 2,
        },
        "optim": {"lr": 1e-3, "grad_clip": 1.0},
        "scheduler": {"name": "constant", "warmup_steps": 1},
        "params": {
            "rules": [{"match": ["wav_encoder.*", "spk_proj.*"], "trainable": False}],
        },
        "precision": {"mode": "fp32"},
        "update_guard": {"action": "off"},
        "checkpoint": {"every": 2, "keep_last": 5, "resume": resume},
        "log": {"tensorboard": False},
        "eval": {"every": 0, "at_end": False},
    }


def _losses(run: Path) -> list[float]:
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    return [r["loss/total"] for r in rows if r.get("kind") == "train" and "loss/total" in r]


def test_trainer_runs_saves_and_resumes_exactly(tmp_path: Path) -> None:
    full = build_trainer(config_from_dict(_config(tmp_path, "full", max_steps=4)))
    assert full.fit().status == "completed"
    ref_losses = _losses(tmp_path / "full")
    assert len(ref_losses) == 4 and all(torch.isfinite(torch.tensor(ref_losses)))

    rows = [json.loads(x) for x in (tmp_path / "full" / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if r.get("kind") == "train"]
    for key in ("loss/grow", "loss/w2", "loss/stop_sup", "loss/cer", "loss/rollout_s"):
        assert key in train[0], key
    assert (tmp_path / "full" / "rl_rollouts.jsonl").is_file()

    ckpt = CheckpointManager(tmp_path / "full" / "checkpoints").latest()
    assert ckpt is not None
    state = CheckpointManager.load(ckpt)
    assert not any(k.startswith("reference") for k in state["model"])
    assert not any(k.startswith("wav_encoder") for k in state["model"])

    # interrupted run: 2 steps, then resume to 4 -> the same loss sequence
    first = build_trainer(config_from_dict(_config(tmp_path, "part", max_steps=2)))
    first.fit()
    second = build_trainer(config_from_dict(_config(tmp_path, "part", max_steps=4)))
    assert second.step == 2
    second.fit()
    resumed = _losses(tmp_path / "part")
    assert resumed == pytest.approx(ref_losses, rel=1e-5, abs=1e-6)


def test_reference_stays_at_init_after_training(tmp_path: Path) -> None:
    trainer = build_trainer(config_from_dict(_config(tmp_path, "ref", max_steps=2)))
    ref = trainer.loss_fn.reference
    before = {k: v.clone() for k, v in ref.state_dict().items()}
    trainer.fit()
    for k, v in ref.state_dict().items():
        torch.testing.assert_close(v, before[k], msg=k)
    moved = [
        k
        for k, v in trainer.model.state_dict().items()
        if k in before and not torch.equal(v, before[k])
    ]
    assert moved  # the policy moved, the reference did not


def test_cli_main(tmp_path: Path) -> None:
    cfg = _config(tmp_path, "cli", max_steps=1)
    path = tmp_path / "rl.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert main(["--config", str(path), "--override", "loss.kwargs.beta_w2=0"]) == 0
    assert (tmp_path / "cli" / "checkpoints").is_dir()
