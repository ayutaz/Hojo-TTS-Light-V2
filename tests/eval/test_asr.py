"""ASR registry / presets (no model is loaded in CI)."""

from __future__ import annotations

import numpy as np
import pytest

from hojo_jp.eval.asr import PRESETS, MockASR, available_backends, load_asr, resolve_model


def test_mock_asr_by_key_and_function() -> None:
    asr = load_asr({"backend": "mock", "mapping": {"a": "こんにちは"}})
    wav = np.zeros(16000, dtype=np.float32)
    assert asr.transcribe(wav, 16000, key="a") == "こんにちは"
    assert asr.transcribe(wav, 16000, key="missing") == ""
    fn = MockASR(fn=lambda w, sr, key: f"{len(w) / sr:.1f}")
    assert fn.transcribe(wav, 16000) == "1.0"
    assert asr.describe()["backend"] == "mock"


def test_all_backends_registered() -> None:
    assert {"hf_whisper", "faster_whisper", "mlx_whisper", "nemo", "parakeet_mlx", "mock"} <= set(
        available_backends()
    )


def test_presets_resolve_per_backend() -> None:
    assert resolve_model("kotoba-whisper-v2.0", "hf_whisper") == "kotoba-tech/kotoba-whisper-v2.0"
    assert resolve_model("kotoba-whisper-v2.0", "mlx_whisper") == "kaiinui/kotoba-whisper-v2.0-mlx"
    assert resolve_model("whisper-large-v3", "faster_whisper") == "large-v3"
    assert resolve_model("whisper-large-v3", "mlx_whisper") == "mlx-community/whisper-large-v3-mlx"
    # explicit ids pass through untouched
    assert resolve_model("org/some-model", "hf_whisper") == "org/some-model"
    assert "parakeet-tdt_ctc-0.6b-ja" in PRESETS


def test_unknown_backend_or_preset_mismatch() -> None:
    with pytest.raises(KeyError):
        load_asr({"backend": "nope"})
    with pytest.raises(KeyError):
        load_asr({"backend": "nemo", "model": "whisper-large-v3"})


def test_backends_construct_lazily() -> None:
    # Constructing must not import heavy libraries or download anything.
    for backend, model in (
        ("hf_whisper", "whisper-large-v3"),
        ("faster_whisper", "whisper-large-v3"),
        ("mlx_whisper", "kotoba-whisper-v2.0"),
        ("nemo", "parakeet-tdt_ctc-0.6b-ja"),
        ("parakeet_mlx", "parakeet-tdt_ctc-0.6b-ja"),
    ):
        asr = load_asr({"backend": backend, "model": model})
        d = asr.describe()
        assert d["backend"] == backend and d["model"]
        assert d["language"] == "ja"
