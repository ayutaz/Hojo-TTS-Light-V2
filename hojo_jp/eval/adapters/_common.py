"""Helpers shared by the Hojo adapters. Heavy imports stay inside functions."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

HF_REPO_ID = "HojoAI/Hojo-TTS-Light-V2"
SAMPLE_RATE = 24000

# Upstream sampling defaults (infer.py / onnx/infer.py CLI defaults).
GENERATION_DEFAULTS: dict[str, Any] = {
    "stop_threshold": 0.3,
    "max_decode_length": 750,
    "min_decode_length": 1,
    "max_audio_seconds": 300.0,
    "n_samples": 1,
    "feedback": "first",
    "feedback_ema": 0.0,
}


def repo_root(override: str | os.PathLike[str] | None = None) -> Path:
    """Directory holding the upstream ``model/``, ``utils/`` and ``onnx/`` code."""
    candidates: list[Path] = []
    if override is not None:
        candidates.append(Path(override))
    if os.environ.get("HOJO_REPO_ROOT"):
        candidates.append(Path(os.environ["HOJO_REPO_ROOT"]))
    candidates.append(Path(__file__).resolve().parents[3])
    candidates.append(Path.cwd())
    for cand in candidates:
        root = cand.expanduser().resolve()
        if (root / "model").is_dir() and (root / "utils").is_dir():
            return root
    raise FileNotFoundError(
        "upstream Hojo code (model/, utils/) not found; pass repo_root= or set HOJO_REPO_ROOT"
    )


def ensure_sys_path(*paths: Path) -> None:
    for path in reversed(paths):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def resolve_model_dir(model_dir: str | os.PathLike[str] | None) -> Path:
    """Explicit dir > ``$HOJO_MODEL_DIR`` > local HF cache snapshot (never downloads)."""
    chosen = model_dir if model_dir is not None else os.environ.get("HOJO_MODEL_DIR")
    if chosen:
        path = Path(chosen).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"model_dir not found: {path}")
        return path
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(HF_REPO_ID, local_files_only=True)).resolve()
    except Exception as exc:
        raise FileNotFoundError(
            f"{HF_REPO_ID} is not in the local Hugging Face cache; download it first "
            "(download_model_from_hf.sh) or pass model_dir="
        ) from exc


def check_hf_package(model_dir: Path) -> None:
    """Fail early (before importing torch) when the split HF package is incomplete."""
    required = [
        "config.json",
        "tokenizer",
        "cuda/llm/model.safetensors",
        "cuda/llm/online_adapters.safetensors",
        "cuda/dit/model.safetensors",
        "cuda/audio_vae/model.safetensors",
    ]
    missing = [rel for rel in required if not (model_dir / rel).exists()]
    if missing:
        raise FileNotFoundError(f"incomplete Hojo HF package at {model_dir}: missing {missing}")


def resolve_reference(per_call: str | None, default: str | None) -> str:
    ref = per_call if per_call is not None else default
    if ref is None:
        raise ValueError(
            "Hojo-TTS-Light V2 is voice-clone only: pass reference_audio to the factory or the call"
        )
    path = Path(ref).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"reference audio not found: {path}")
    return str(path.resolve())


def check_choice(name: str, value: Any, choices: tuple[Any, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


@contextmanager
def temporary_env(values: Mapping[str, str]) -> Iterator[None]:
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def load_hf_model(model_dir: Path, *, diffusion_steps: int, device: Any) -> Any:
    """Load the split HF package with the upstream loader (CPU first, caller moves it)."""
    import argparse

    import torch
    from model.hf_load import load_model_from_hf

    args = argparse.Namespace(diffusion_steps=int(diffusion_steps))
    return load_model_from_hf(model_dir, args, torch.device(device))


def strip_prefixes(key: str) -> str:
    """Drop DDP / Fabric wrapper prefixes (same rule as the upstream finetune loader)."""
    changed = True
    while changed:
        changed = False
        for prefix in ("_forward_module.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key
