"""File layout and key names of the published Hojo-TTS-Light V2 HF package.

The official loader (``model/hf_load.py::merge_online_tts_weights``) concatenates
``cuda/llm/model.safetensors``, ``cuda/dit/model.safetensors`` and
``cuda/llm/online_adapters.safetensors`` into one state dict whose keys are read by
``model/tts/core/modeling.py``. This module is the inverse mapping: training-side
``OnlineWavTtsModel`` keys -> package keys.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

LLM_FILE = "cuda/llm/model.safetensors"
ADAPTERS_FILE = "cuda/llm/online_adapters.safetensors"
DIT_FILE = "cuda/dit/model.safetensors"
LOCENC_FILE = "cuda/locenc/model.safetensors"
#: Files rebuilt from a training state dict (``LOCENC_FILE`` only if its keys are given).
WEIGHT_FILES = (LLM_FILE, ADAPTERS_FILE, DIT_FILE, LOCENC_FILE)
#: Files the official loader merges (``hf_load.merge_online_tts_weights``).
MERGED_FILES = (LLM_FILE, DIT_FILE, ADAPTERS_FILE)

CONFIG_FILE = "config.json"
EXPORT_META_FILE = "export_meta.json"
TOKENIZER_DIR = "tokenizer"
ONNX_DIR = "onnx"
#: Extra provenance file written next to the official files (ignored by official code).
META_FILE = "hojo_jp_export.json"

EMBED_KEY = "qwen_backbone.embed_tokens.weight"

# Wrappers added by DDP / Lightning Fabric / torch.compile.
_WRAPPER_PREFIXES = ("module.", "_forward_module.", "_orig_mod.")
# OnlineWavTtsModel attribute -> package prefix.
_RENAMES = (
    ("lm.model.", "qwen_backbone."),
    ("audio_diffusion_head.", "head."),
)
# Keys that are already package keys.
_PACKAGE_PREFIXES = (
    "qwen_backbone.",
    "head.",
    "vae_to_lm.",
    "vae_input_norm.",
    "lm_speaker_linear.",
    "stop_predictor.",
    "locenc.",
    "locenc_to_lm_proj.",
)
_PACKAGE_KEYS = ("speech_scaling_factor", "speech_bias_factor")
# Not part of the trainable package: tied lm_head, the unused audio_head, frozen codecs.
_DROPPED_PREFIXES = ("lm.lm_head.", "audio_head.", "wav_encoder.", "speaker_encoder.")


def _strip_wrappers(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in _WRAPPER_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def to_hf_key(key: str) -> str | None:
    """Package key for a training-side key, or ``None`` if the key is not exported.

    Raises ``ValueError`` for LoRA adapters (merge them first) and unknown keys.
    """
    key = _strip_wrappers(key)
    if "lora_" in key or ".base_layer." in key or key.startswith("base_model."):
        raise ValueError(
            f"LoRA / PEFT key {key!r}: merge the adapters (merge_and_unload) before export"
        )
    if key.startswith(_DROPPED_PREFIXES):
        return None
    for src, dst in _RENAMES:
        if key.startswith(src):
            return dst + key[len(src) :]
    if key in _PACKAGE_KEYS or key.startswith(_PACKAGE_PREFIXES):
        return key
    raise ValueError(f"unknown state_dict key {key!r} (not part of the Hojo HF package)")


def to_hf_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename a training-side state dict to package keys (dropping frozen / tied keys)."""
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        hf_key = to_hf_key(key)
        if hf_key is None:
            continue
        if hf_key in out:
            raise ValueError(f"duplicate key after renaming: {key!r} -> {hf_key!r}")
        out[hf_key] = value
    return out


def affects_onnx(hf_key: str) -> bool:
    """Whether the published ONNX graphs bake this tensor in.

    The text embedding lookup, speaker projection, stop head and latent scalars run in
    torch (``onnx/cpu/engine.py``); the Qwen layers, the latent adapter and the DiT are
    inside the ORT graphs.
    """
    if hf_key == EMBED_KEY:
        return False
    return hf_key.startswith(("qwen_backbone.", "vae_to_lm.", "vae_input_norm.", "head."))
