"""Pluggable ASR backends for CER evaluation.

Every backend takes 16 kHz-resamplable mono float32 audio and returns plain text. Models
load lazily on the first ``transcribe`` call, so building a backend (and the CI tests)
never imports torch / mlx / ctranslate2 or downloads weights.

Decoding defaults follow docs/research/related-work.md §5.7: ``language="ja"``, greedy
(temperature 0, no fallback), no initial prompt, ``condition_on_previous_text=False``.
``describe()`` returns everything that affects the transcript; it goes into the report.

CuteTTS-jp compatibility: CuteTTS-jp transcribes with ``kotoba-tech/kotoba-whisper-v2.0``
through transformers ``generate(language="ja", task="transcribe", max_new_tokens=128)``
(fp16 on CUDA). Use ``backend: hf_whisper, model: kotoba-whisper-v2.0, max_new_tokens: 128``
for numbers that are compared with it. ``mlx_whisper`` runs the same weights converted to
MLX on a Mac (handy, but not bit-identical to the transformers path).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .backends import (
    FasterWhisperASR,
    HFWhisperASR,
    MLXWhisperASR,
    NemoASR,
    ParakeetMLXASR,
)
from .base import ASRBackend, MockASR

#: preset -> backend -> model id
PRESETS: dict[str, dict[str, str]] = {
    "kotoba-whisper-v2.0": {
        "hf_whisper": "kotoba-tech/kotoba-whisper-v2.0",
        "mlx_whisper": "kaiinui/kotoba-whisper-v2.0-mlx",
        "faster_whisper": "kotoba-tech/kotoba-whisper-v2.0-faster",
    },
    "whisper-large-v3": {
        "hf_whisper": "openai/whisper-large-v3",
        "mlx_whisper": "mlx-community/whisper-large-v3-mlx",
        "faster_whisper": "large-v3",
    },
    "whisper-large-v3-turbo": {
        "hf_whisper": "openai/whisper-large-v3-turbo",
        "mlx_whisper": "mlx-community/whisper-large-v3-turbo",
        "faster_whisper": "large-v3-turbo",
    },
    "kana-whisper": {"hf_whisper": "sbintuitions/kana-whisper"},
    "whisper-small": {
        "hf_whisper": "openai/whisper-small",
        "mlx_whisper": "mlx-community/whisper-small-mlx",
        "faster_whisper": "small",
    },
    "whisper-base": {
        "hf_whisper": "openai/whisper-base",
        "mlx_whisper": "mlx-community/whisper-base-mlx",
        "faster_whisper": "base",
    },
    "parakeet-tdt_ctc-0.6b-ja": {
        "nemo": "nvidia/parakeet-tdt_ctc-0.6b-ja",
        "parakeet_mlx": "mlx-community/parakeet-tdt_ctc-0.6b-ja",
    },
    "reazonspeech-nemo-v2": {"nemo": "reazon-research/reazonspeech-nemo-v2"},
}

_BACKENDS: dict[str, Callable[..., ASRBackend]] = {
    "hf_whisper": HFWhisperASR,
    "faster_whisper": FasterWhisperASR,
    "mlx_whisper": MLXWhisperASR,
    "nemo": NemoASR,
    "parakeet_mlx": ParakeetMLXASR,
    "mock": MockASR,
}


def available_backends() -> tuple[str, ...]:
    return tuple(_BACKENDS)


def resolve_model(model: str, backend: str) -> str:
    preset = PRESETS.get(model)
    if preset is None:
        return model
    if backend not in preset:
        raise KeyError(f"preset {model!r} has no model for backend {backend!r}: {sorted(preset)}")
    return preset[backend]


def load_asr(config: Mapping[str, Any]) -> ASRBackend:
    """Build a backend from a config mapping ``{"backend": ..., "model": ..., **options}``."""
    opts = dict(config)
    backend = str(opts.pop("backend"))
    if backend not in _BACKENDS:
        raise KeyError(f"unknown ASR backend {backend!r}; known: {available_backends()}")
    if backend == "mock":
        return MockASR(**opts)
    model = str(opts.pop("model", "whisper-large-v3"))
    return _BACKENDS[backend](model=resolve_model(model, backend), preset=model, **opts)


__all__ = [
    "ASRBackend",
    "MockASR",
    "PRESETS",
    "available_backends",
    "load_asr",
    "resolve_model",
]
