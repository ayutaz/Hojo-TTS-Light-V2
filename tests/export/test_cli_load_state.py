"""``python -m hojo_jp.export package --state``: loading trainer checkpoints."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from hojo_jp.export.__main__ import load_state


def _trainer_like_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    model = {"lm.model.norm.weight": torch.ones(4), "stop_predictor.weight": torch.zeros(2, 4)}
    torch.save(
        {"model": model, "step": 10, "rng": {"numpy": np.random.get_state()}, "note": "x"},
        path,
    )
    return model


def test_trainer_checkpoint_needs_trusted(tmp_path: Path) -> None:
    path = tmp_path / "step-00000010.pt"
    _trainer_like_checkpoint(path)
    with pytest.raises(pickle.UnpicklingError):
        load_state(path)


def test_trainer_checkpoint_trusted_returns_model_tensors(tmp_path: Path) -> None:
    path = tmp_path / "step-00000010.pt"
    model = _trainer_like_checkpoint(path)
    state = load_state(path, trusted=True)
    assert set(state) == set(model)
    for k, v in model.items():
        assert torch.equal(state[k], v)


def test_plain_state_dict_loads_without_trusted(tmp_path: Path) -> None:
    path = tmp_path / "state.pt"
    torch.save({"model": {"a": torch.arange(3)}}, path)
    assert torch.equal(load_state(path)["a"], torch.arange(3))
