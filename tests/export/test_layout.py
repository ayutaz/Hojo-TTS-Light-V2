"""Key mapping between training-side state dicts and the published HF package."""

from __future__ import annotations

import pytest
import torch

from hojo_jp.export.layout import (
    ADAPTERS_FILE,
    DIT_FILE,
    EMBED_KEY,
    LLM_FILE,
    affects_onnx,
    to_hf_key,
    to_hf_state_dict,
)


def _t() -> torch.Tensor:
    return torch.zeros(1)


def test_model_keys_are_renamed_to_package_keys() -> None:
    out = to_hf_state_dict(
        {
            "lm.model.layers.0.mlp.up_proj.weight": _t(),
            "lm.model.embed_tokens.weight": _t(),
            "audio_diffusion_head.in_proj.weight": _t(),
            "vae_to_lm.weight": _t(),
            "stop_predictor.bias": _t(),
            "speech_scaling_factor": _t(),
        }
    )
    assert set(out) == {
        "qwen_backbone.layers.0.mlp.up_proj.weight",
        EMBED_KEY,
        "head.in_proj.weight",
        "vae_to_lm.weight",
        "stop_predictor.bias",
        "speech_scaling_factor",
    }


def test_package_keys_pass_through() -> None:
    keys = ["qwen_backbone.norm.weight", "head.out_proj.bias", "locenc.in_proj.weight"]
    assert [to_hf_key(k) for k in keys] == keys


@pytest.mark.parametrize(
    "key",
    [
        "module.lm.model.norm.weight",
        "_forward_module.lm.model.norm.weight",
        "_orig_mod.lm.model.norm.weight",
        "module._forward_module._orig_mod.lm.model.norm.weight",
    ],
)
def test_distributed_and_compile_prefixes_are_stripped(key: str) -> None:
    assert to_hf_key(key) == "qwen_backbone.norm.weight"


@pytest.mark.parametrize(
    "key",
    [
        "lm.lm_head.weight",  # tied to embed_tokens
        "audio_head.weight",  # unused, frozen
        "wav_encoder.encoder.block.0.bias",  # frozen VAE, copied from base
        "speaker_encoder.linear.weight",  # frozen ECAPA, copied from base
    ],
)
def test_frozen_or_tied_keys_are_dropped(key: str) -> None:
    assert to_hf_key(key) is None
    assert to_hf_state_dict({key: _t()}) == {}


def test_lora_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="LoRA"):
        to_hf_state_dict({"lm.model.layers.0.self_attn.q_proj.lora_A.default.weight": _t()})


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="mystery"):
        to_hf_state_dict({"mystery.weight": _t()})


def test_duplicate_after_rename_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        to_hf_state_dict({"lm.model.norm.weight": _t(), "qwen_backbone.norm.weight": _t()})


def test_affects_onnx() -> None:
    assert affects_onnx("qwen_backbone.layers.0.mlp.up_proj.weight")
    assert affects_onnx("qwen_backbone.norm.weight")
    assert affects_onnx("vae_to_lm.weight")
    assert affects_onnx("head.decoder.layers.0.mlp.up_proj.weight")
    # Torch-side only: embedding lookup, speaker projection, stop head, latent scalars.
    assert not affects_onnx(EMBED_KEY)
    assert not affects_onnx("lm_speaker_linear.weight")
    assert not affects_onnx("stop_predictor.weight")
    assert not affects_onnx("speech_scaling_factor")


def test_file_constants() -> None:
    assert LLM_FILE == "cuda/llm/model.safetensors"
    assert ADAPTERS_FILE == "cuda/llm/online_adapters.safetensors"
    assert DIT_FILE == "cuda/dit/model.safetensors"
