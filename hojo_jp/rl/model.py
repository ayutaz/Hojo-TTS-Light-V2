"""Policy / reference construction: the SFT model (J1) loaded from its checkpoint.

``model.target: hojo_jp.rl.model:build_policy_model`` with the ``build_online_tts_model``
kwargs plus ``init``:

* ``init: <.../checkpoints/step-00120000.pt>`` (a ``hojo_jp.train`` checkpoint, ``model`` holds
  the trainable or full state dict) or a ``.safetensors`` state dict: built from the
  (kana-extended) package like J1, then the weights are loaded on top.
* an exported package (``python -m hojo_jp.export package``): no ``init``; point
  ``hf_dir`` at the package and set ``tokenizer_extension: false`` (the package already has
  the extended tokenizer). The job script does this when ``INIT`` is a directory.

The reference model of the W2 term is built by calling the same target a second time
(:mod:`hojo_jp.rl.cli`), never by copying the policy: the policy is restored from the RL
checkpoint on resume, the reference must stay at ``init``. (A ``deepcopy`` would also keep the
DiT-condition closure pointing at the policy's head.)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import nn

from hojo_jp.rl.forward import enable_rl_forward

#: parameters that a J1 checkpoint must contain (trainable or full state)
CORE_PREFIXES = ("lm.model.layers.", "audio_diffusion_head.", "stop_predictor.", "vae_to_lm.")


def read_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"init checkpoint not found: {p}")
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(p)))
    # our own trainer files hold numpy / python RNG states -> weights_only=False
    obj: Any = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(obj, Mapping) and isinstance(obj.get("model"), Mapping):
        obj = obj["model"]
    if not isinstance(obj, Mapping):
        raise TypeError(f"{p} does not contain a state dict")
    return {str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def load_init_weights(
    model: nn.Module,
    path: str | Path,
    *,
    required_prefixes: Sequence[str] = CORE_PREFIXES,
) -> dict[str, int]:
    """Load a J1 state dict onto ``model``; unknown keys and missing core groups are errors."""
    state = read_state_dict(path)
    own = model.state_dict()
    unexpected = sorted(k for k in state if k not in own)
    if unexpected:
        raise KeyError(f"{path}: {len(unexpected)} keys not in the model, e.g. {unexpected[:5]}")
    for prefix in required_prefixes:
        if any(k.startswith(prefix) for k in own) and not any(k.startswith(prefix) for k in state):
            raise KeyError(f"{path}: no parameter under {prefix!r} (not a J1 checkpoint?)")
    shape_bad = [k for k, v in state.items() if tuple(v.shape) != tuple(own[k].shape)]
    if shape_bad:
        raise ValueError(f"{path}: shape mismatch for {shape_bad[:5]} (tokenizer extension?)")
    model.load_state_dict(state, strict=False)
    report = {"loaded": len(state), "model_keys": len(own)}
    logger.info("loaded init weights from {}: {}", path, report)
    return report


def build_policy_model(init: str | None = None, **builder_kwargs: Any) -> nn.Module:
    """``build_online_tts_model(**builder_kwargs)`` + ``init`` weights + the RL forward."""
    from hojo_jp.train.model_builder import build_online_tts_model

    model = build_online_tts_model(**builder_kwargs)
    if init:
        load_init_weights(model, init)
    return enable_rl_forward(model)


def freeze_reference(model: nn.Module) -> nn.Module:
    model.requires_grad_(False)
    model.eval()
    return model


__all__ = ["build_policy_model", "freeze_reference", "load_init_weights", "read_state_dict"]
