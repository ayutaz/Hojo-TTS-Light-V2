"""hojo_jp.train.losses must reproduce the verified probe loss (scripts/train_probe)."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

from hojo_jp.train.losses import (
    FlowMatchingStopLoss,
    HojoTrainForward,
    bind_dit_conditions,
    enable_packed_forward,
)

from .hojo_fakes import FakeOnlineTts, fake_packed_batch, load_probe_losses


def _run(loss_fn: Any, model: torch.nn.Module, batch: dict, seed: int = 3) -> dict:
    torch.manual_seed(seed)
    out = loss_fn(model, batch)
    out["total"].backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return {"out": {k: float(v) for k, v in out.items()}, "grads": grads}


def test_official_forward_fails_without_bound_conditions() -> None:
    model = FakeOnlineTts()
    with pytest.raises(ValueError, match="cfg_strength is required"):
        model._forward_multimodal_batch(**fake_packed_batch())


@pytest.mark.parametrize("wrap", ["raw", "packed_forward"])
def test_same_loss_and_grads_as_probe(wrap: str) -> None:
    probe = load_probe_losses()
    torch.manual_seed(0)
    base = FakeOnlineTts()
    m_probe, m_new = copy.deepcopy(base), copy.deepcopy(base)
    if wrap == "packed_forward":
        enable_packed_forward(m_new)
    batch = fake_packed_batch()
    ref = _run(probe.FlowMatchingStopLoss(), m_probe, batch)
    new = _run(FlowMatchingStopLoss(), m_new, batch)
    assert set(new["out"]) == {"total", "fm", "stop", "truncated_rows"}
    for k in ("total", "fm", "stop", "truncated_rows"):
        assert new["out"][k] == ref["out"][k], k
    assert ref["grads"].keys() == new["grads"].keys()
    for n, g in ref["grads"].items():
        torch.testing.assert_close(new["grads"][n], g, rtol=0, atol=0)


def test_binding_is_idempotent_and_fixes_conditions() -> None:
    model = FakeOnlineTts()
    calls: list[tuple[float, float]] = []
    orig = type(model.audio_diffusion_head)._predict

    def spy(self: Any, *a: Any, cfg_strength: Any = None, dt: Any = None, **kw: Any) -> Any:
        calls.append((cfg_strength, dt))
        call: Any = orig
        return call(self, *a, cfg_strength=cfg_strength, dt=dt, **kw)

    setattr(type(model.audio_diffusion_head), "_predict", spy)  # noqa: B010
    try:
        bind_dit_conditions(model)
        bind_dit_conditions(model)
        model._forward_multimodal_batch(**fake_packed_batch())
    finally:
        setattr(type(model.audio_diffusion_head), "_predict", orig)  # noqa: B010
    assert calls == [(0.0, 0.0)]


def test_dit_runs_in_fp32_under_autocast() -> None:
    model = FakeOnlineTts()
    seen: list[torch.dtype] = []
    orig_proj = model.audio_diffusion_head.proj.forward

    def proj(x: torch.Tensor) -> torch.Tensor:
        out = orig_proj(x)
        seen.append(out.dtype)
        return out

    setattr(model.audio_diffusion_head.proj, "forward", proj)  # noqa: B010
    loss_fn = FlowMatchingStopLoss()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = loss_fn(model, fake_packed_batch())
    assert seen == [torch.float32]
    assert torch.isfinite(out["total"])


def test_truncated_rows_lose_their_stop_label() -> None:
    model = FakeOnlineTts()
    batch: dict[str, Any] = dict(fake_packed_batch())
    frames = batch["audio_loss_mask"].sum(1)
    batch["target_frames"] = frames + torch.tensor([0, 2, 0])  # row 1 was cut
    batch["meta"] = {"utt_ids": ["a", "b", "c"]}
    captured: dict = {}
    orig = model._forward_multimodal_batch

    def capture(**kw: Any) -> Any:
        captured.update(kw)
        return orig(**kw)

    setattr(model, "_forward_multimodal_batch", capture)  # noqa: B010
    out = FlowMatchingStopLoss()(model, batch)
    assert float(out["truncated_rows"]) == 1.0
    assert captured["stop_labels"][1].sum() == 0
    assert captured["stop_labels"][0].sum() == 1
    assert batch["stop_labels"][1].sum() == 1  # caller's batch untouched


def test_ddp_like_wrapper_requires_packed_forward() -> None:
    class Wrapper(torch.nn.Module):
        def __init__(self, module: torch.nn.Module) -> None:
            super().__init__()
            self.module = module

        def forward(self, **kw: Any) -> Any:
            return self.module(**kw)

    batch = fake_packed_batch()
    with pytest.raises(TypeError, match="enable_packed_forward"):
        FlowMatchingStopLoss()(Wrapper(FakeOnlineTts()), batch)
    out = FlowMatchingStopLoss()(Wrapper(enable_packed_forward(FakeOnlineTts())), batch)
    assert torch.isfinite(out["total"])
    out2 = FlowMatchingStopLoss()(Wrapper(HojoTrainForward(FakeOnlineTts())), batch)
    assert torch.isfinite(out2["total"])


def test_packed_forward_keeps_parameter_names() -> None:
    model = FakeOnlineTts()
    names = [n for n, _ in model.named_parameters()]
    enable_packed_forward(model)
    assert [n for n, _ in model.named_parameters()] == names
