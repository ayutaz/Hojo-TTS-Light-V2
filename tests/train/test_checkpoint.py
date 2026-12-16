from __future__ import annotations

from pathlib import Path

import pytest
import torch

from hojo_jp.train.checkpoint import (
    CheckpointManager,
    atomic_torch_save,
    git_info,
    load_model_state,
    model_state_for_save,
)
from hojo_jp.train.dummy import DummyTtsModel


def test_atomic_save_leaves_no_tmp(tmp_path: Path) -> None:
    target = tmp_path / "a.pt"
    atomic_torch_save({"x": torch.ones(2)}, target)
    assert target.is_file()
    assert [p.name for p in tmp_path.iterdir()] == ["a.pt"]


def test_failed_save_keeps_previous(tmp_path: Path) -> None:
    target = tmp_path / "a.pt"
    atomic_torch_save({"v": 1}, target)

    class Boom:
        def __reduce__(self) -> tuple[object, ...]:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        atomic_torch_save({"v": Boom()}, target)
    assert torch.load(target, weights_only=False)["v"] == 1
    assert [p.name for p in tmp_path.iterdir()] == ["a.pt"]


def test_manager_keeps_last_n_and_finds_latest(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path, keep_last=2)
    for step in (5, 10, 15):
        mgr.save({"step": step}, step)
    assert [s for s, _ in mgr.list()] == [10, 15]
    latest = mgr.latest()
    assert latest is not None and mgr.load(latest)["step"] == 15
    (tmp_path / ".step-00000020.pt.tmp-123").write_bytes(b"partial")
    assert mgr.latest() == latest


def test_trainable_only_state(tmp_path: Path) -> None:
    model = DummyTtsModel()
    for p in model.audio_diffusion_head.parameters():
        p.requires_grad_(False)
    state = model_state_for_save(model, "trainable")
    assert not any(k.startswith("audio_diffusion_head.") for k in state)
    assert "lm.model.embed_tokens.weight" in state
    full = model_state_for_save(model, "full")
    assert any(k.startswith("audio_diffusion_head.") for k in full)

    other = DummyTtsModel()
    for p in other.audio_diffusion_head.parameters():
        p.requires_grad_(False)
    load_model_state(other, state, "trainable")
    assert torch.equal(other.lm.model.embed_tokens.weight, model.lm.model.embed_tokens.weight)
    state.pop("stop_predictor.weight")
    with pytest.raises(KeyError, match="stop_predictor"):
        load_model_state(other, state, "trainable")


def test_git_info_shape() -> None:
    info = git_info(Path(__file__).resolve().parent)
    assert set(info) == {"commit", "dirty"}
