from __future__ import annotations

import socket
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
import torch

from hojo_jp.train import trainer as trainer_mod
from hojo_jp.train.dummy import DummyTtsLoss
from hojo_jp.train.hooks import EvalContext
from hojo_jp.train.trainer import Trainer

from .conftest import read_jsonl, train_rows

J0_PARAMS = {
    "default_trainable": False,
    "rules": [
        {"match": ["lm.*", "vae_to_lm.*", "vae_input_norm.*"], "trainable": True},
        {"match": ["lm_speaker_linear.*", "stop_predictor.*"], "trainable": True},
    ],
}
GROUPS = {
    "text_embedding": ["lm.model.embed_tokens.*"],
    "lm_layers": ["lm.model.layers.*", "lm.model.norm.*"],
    "audio_in": ["vae_to_lm.*", "vae_input_norm.*"],
}


def test_loss_decreases_and_metrics_logged(make_config: Callable[..., Any]) -> None:
    cfg = make_config(run={"max_steps": 30}, log={"module_groups": GROUPS})
    result = Trainer(cfg).fit()
    assert result.status == "completed" and result.step == 30
    rows = train_rows(Path(cfg.run.output_dir) / "metrics.jsonl")
    assert [r["step"] for r in rows] == list(range(1, 31))
    first = sum(r["loss/total"] for r in rows[:3]) / 3
    last = sum(r["loss/total"] for r in rows[-3:]) / 3
    assert last < first
    row = rows[-1]
    for key in (
        "loss/fm",
        "loss/stop",
        "lr",
        "grad_norm",
        "grad_norm/text_embedding",
        "grad_norm/lm_layers",
        "update_ratio/audio_in",
        "moved_ratio/lm_layers",
        "step_time_s",
        "samples_per_s",
        "samples_seen",
        "nonfinite_total",
    ):
        assert key in row, key
    assert row["samples_seen"] == 30 * 4
    assert row["moved_ratio/lm_layers"] > 0.9
    assert "peak_mem_mb" in row


def test_frozen_modules_do_not_change(make_config: Callable[..., Any]) -> None:
    cfg = make_config(params=J0_PARAMS)
    tr = Trainer(cfg)
    before = {k: v.clone() for k, v in tr.model.state_dict().items()}
    tr.fit()
    after = tr.model.state_dict()
    for key, value in before.items():
        if key.startswith(("audio_diffusion_head.", "wav_encoder.", "speaker_encoder.")):
            assert torch.equal(value, after[key]), key
    assert not torch.equal(before["stop_predictor.weight"], after["stop_predictor.weight"])


def test_grad_accumulation_matches_large_batch(make_config: Callable[..., Any]) -> None:
    common: dict[str, Any] = {
        "model": {"target": "hojo_jp.train.dummy:build_dummy_model", "kwargs": {"dropout": 0.0}},
        "loss": {"target": "hojo_jp.train.dummy:DummyTtsLoss", "kwargs": {"noise": False}},
        "run": {"max_steps": 3},
    }
    big = Trainer(make_config("big", data={"batch_size": 4}, **common))
    big.fit()
    acc = Trainer(
        make_config("acc", data={"batch_size": 2}, optim={"grad_accum_steps": 2}, **common)
    )
    acc.fit()
    for (name, p1), (_, p2) in zip(
        big.model.named_parameters(), acc.model.named_parameters(), strict=True
    ):
        torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-6, msg=name)


def test_grad_clip_uses_configured_norm(
    make_config: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[float] = []
    real = trainer_mod.clip_grad_norm_

    def spy(params: Any, max_norm: float, **kw: Any) -> torch.Tensor:
        seen.append(max_norm)
        return real(params, max_norm, **kw)

    monkeypatch.setattr(trainer_mod, "clip_grad_norm_", spy)
    Trainer(make_config(optim={"grad_clip": 0.25}, run={"max_steps": 2})).fit()
    assert seen == [0.25, 0.25]


class NanAt:
    """Wraps the dummy loss and returns NaN on selected optimizer steps (1-based)."""

    def __init__(self, steps: set[int] | Callable[[int], bool], accum: int = 1) -> None:
        self.inner = DummyTtsLoss()
        self.calls = 0
        self.accum = accum
        self.pred = steps if callable(steps) else (lambda s: s in steps)

    def __call__(self, model: torch.nn.Module, batch: Any) -> Mapping[str, torch.Tensor]:
        self.calls += 1
        step = (self.calls - 1) // self.accum + 1
        out = dict(self.inner(model, batch))
        if self.pred(step):
            out["total"] = out["total"] * float("nan")
        return out


def test_nonfinite_step_is_skipped_and_counted(make_config: Callable[..., Any]) -> None:
    cfg = make_config(run={"max_steps": 5})
    tr = Trainer(cfg, loss_fn=NanAt({3}))
    snapshots: dict[int, dict[str, torch.Tensor]] = {}

    def snap(ctx: EvalContext) -> None:
        snapshots[ctx.step] = {k: v.clone() for k, v in ctx.model.state_dict().items()}

    tr.eval_hooks = [snap]
    tr.cfg.eval.every = 1
    result = tr.fit()
    assert result.status == "completed" and result.nonfinite_total == 1
    for key in snapshots[2]:
        assert torch.equal(snapshots[2][key], snapshots[3][key]), key
    rows = train_rows(Path(cfg.run.output_dir) / "metrics.jsonl")
    by_step = {r["step"]: r for r in rows}
    assert by_step[3]["skipped"] == 1 and by_step[4]["skipped"] == 0
    assert by_step[5]["nonfinite_total"] == 1 and by_step[5]["nonfinite_consecutive"] == 0


def test_consecutive_nonfinite_stops(make_config: Callable[..., Any]) -> None:
    cfg = make_config(run={"max_steps": 20}, nonfinite={"max_consecutive": 3})
    result = Trainer(cfg, loss_fn=NanAt(lambda s: s >= 3)).fit()
    assert result.status == "diverged"
    assert result.step == 5 and result.nonfinite_total == 3


@pytest.mark.parametrize("mode", ["bf16", "fp16"])
def test_amp_modes_run_on_cpu(make_config: Callable[..., Any], mode: str) -> None:
    cfg = make_config(precision={"mode": mode}, run={"max_steps": 4})
    result = Trainer(cfg).fit()
    assert result.status == "completed"
    rows = train_rows(Path(cfg.run.output_dir) / "metrics.jsonl")
    if mode == "fp16":
        assert "loss_scale" in rows[-1]


def _bf16_lm_model(**kw: Any) -> torch.nn.Module:
    from hojo_jp.train.dummy import build_dummy_model

    model = build_dummy_model(**kw)
    model.lm.to(torch.bfloat16)
    return model


GUARD_COMMON: dict[str, Any] = {
    "precision": {"mode": "bf16"},
    "optim": {"lr": 5e-5},
    "scheduler": {"name": "constant", "warmup_steps": 0},
    "run": {"max_steps": 8},
    "log": {"module_groups": GROUPS},
    "update_guard": {"min_moved_ratio": 0.5, "patience": 2, "action": "stop"},
}


def test_moved_ratio_guard_detects_bf16_freeze(make_config: Callable[..., Any]) -> None:
    """R-020: AdamW updating bf16 weights directly loses most updates to rounding."""
    cfg = make_config(
        precision={"mode": "bf16", "master_dtype": "keep"},
        **{k: v for k, v in GUARD_COMMON.items() if k != "precision"},
    )
    result = Trainer(cfg, model=_bf16_lm_model()).fit()
    assert result.status == "stalled"
    rows = read_jsonl(Path(cfg.run.output_dir) / "metrics.jsonl")
    train = [r for r in rows if r.get("kind") == "train"]
    assert train[-1]["moved_ratio/lm_layers"] < 0.5
    assert any(r.get("kind") == "event" and r.get("event") == "update_guard" for r in rows)


def test_fp32_master_passes_guard(make_config: Callable[..., Any]) -> None:
    cfg = make_config(**GUARD_COMMON)
    tr = Trainer(cfg, model=_bf16_lm_model())
    result = tr.fit()
    assert result.status == "completed"
    model: Any = tr.model
    assert model.lm.model.layers[0].weight.dtype == torch.float32
    rows = train_rows(Path(cfg.run.output_dir) / "metrics.jsonl")
    assert min(r["moved_ratio/lm_layers"] for r in rows) > 0.9


def test_guard_warn_only(make_config: Callable[..., Any]) -> None:
    common = dict(GUARD_COMMON)
    common["update_guard"] = {**GUARD_COMMON["update_guard"], "action": "warn"}
    cfg = make_config(
        **{k: v for k, v in common.items() if k != "precision"},
        precision={"mode": "bf16", "master_dtype": "keep"},
    )
    assert Trainer(cfg, model=_bf16_lm_model()).fit().status == "completed"


def test_eval_hook_runs_and_does_not_perturb_training(make_config: Callable[..., Any]) -> None:
    plain_cfg = make_config("plain")
    Trainer(plain_cfg).fit()
    calls: list[int] = []

    def hook(ctx: EvalContext) -> dict[str, float]:
        calls.append(ctx.step)
        assert not ctx.model.training and not torch.is_grad_enabled()
        torch.rand(1000)  # consumes RNG; must not leak into training
        return {"dummy_metric": float(ctx.step)}

    cfg = make_config("eval", eval={"every": 2, "at_end": True})
    tr = Trainer(cfg, eval_hooks=[hook])
    tr.fit()
    assert calls == [2, 4, 6]
    assert tr.model.training
    a = [r["loss/total"] for r in train_rows(Path(plain_cfg.run.output_dir) / "metrics.jsonl")]
    rows = read_jsonl(Path(cfg.run.output_dir) / "metrics.jsonl")
    b = [r["loss/total"] for r in rows if r.get("kind") == "train"]
    assert a == b
    evals = [r for r in rows if r.get("kind") == "eval"]
    assert [r["eval/dummy_metric"] for r in evals] == [2.0, 4.0, 6.0]


def test_model_transform_hook(make_config: Callable[..., Any]) -> None:
    seen: list[str] = []

    def transform(model: Any) -> torch.nn.Module:
        seen.append(type(model).__name__)
        for p in model.lm.parameters():
            p.requires_grad_(False)
        return model

    cfg = make_config(run={"max_steps": 1})
    tr = Trainer(cfg, transforms=[transform])
    assert seen == ["DummyTtsModel"]
    tr.fit()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_ddp_single_process_gloo(
    make_config: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("USE_LIBUV", "0")  # Windows wheels are built without libuv
    cfg = make_config(
        distributed={"enabled": True}, run={"max_steps": 3}, optim={"grad_accum_steps": 2}
    )
    tr = Trainer(cfg)
    assert isinstance(tr.train_model, torch.nn.parallel.DistributedDataParallel)
    assert tr.fit().status == "completed"
    assert not torch.distributed.is_initialized()
