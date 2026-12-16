"""Tests for hojo_jp.eval.speaker (fake embedders and synthetic signals only, no downloads)."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.eval import speaker
from hojo_jp.eval.speaker import (
    SpeakerEmbedder,
    available_speaker_embedders,
    cosine_similarity,
    load_speaker_embedder,
    pairwise_similarity,
    register_speaker_embedder,
    speaker_similarity,
)

SR = 16000


def _sine(freq: float, seconds: float = 0.5, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class FakeEmbedder:
    """Embedding = dominant frequency mapped onto a circle (same pitch -> same vector)."""

    name = "fake"
    sample_rate = SR

    def __init__(self) -> None:
        self.calls = 0
        self.seen_sr: list[int] = []

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        self.calls += 1
        self.seen_sr.append(sr)
        spec = np.abs(np.fft.rfft(wav))
        freq = float(np.argmax(spec)) * sr / len(wav)
        angle = freq / 1000.0 * (np.pi / 2)  # 0 Hz -> 0 rad, 1000 Hz -> 90 deg
        return np.array([np.cos(angle), np.sin(angle), 0.0], dtype=np.float32)


# --------------------------------------------------------------------------- cosine


def test_cosine_similarity_basic() -> None:
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 3.0])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-1.0)


def test_cosine_similarity_flattens_batch_dim() -> None:
    a = np.array([[1.0, 2.0, 3.0]])
    b = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(a, b) == pytest.approx(1.0)


def test_cosine_similarity_zero_vector_raises() -> None:
    with pytest.raises(ValueError, match="zero"):
        cosine_similarity(np.zeros(3), np.ones(3))


def test_cosine_similarity_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape"):
        cosine_similarity(np.ones(3), np.ones(4))


def test_cosine_similarity_nonfinite_raises() -> None:
    with pytest.raises(ValueError, match="finite"):
        cosine_similarity(np.array([np.nan, 1.0]), np.ones(2))


# --------------------------------------------------------------------------- similarity


def test_fake_embedder_satisfies_protocol() -> None:
    assert isinstance(FakeEmbedder(), SpeakerEmbedder)


def test_speaker_similarity_same_and_different() -> None:
    emb = FakeEmbedder()
    same = speaker_similarity(emb, _sine(200), SR, _sine(200, seconds=0.8), SR)
    diff = speaker_similarity(emb, _sine(200), SR, _sine(950), SR)
    assert same == pytest.approx(1.0, abs=1e-3)
    assert diff < 0.5
    assert isinstance(same, float)


def test_speaker_similarity_passes_original_sr_to_embedder() -> None:
    emb = FakeEmbedder()
    speaker_similarity(emb, _sine(300, sr=24000), 24000, _sine(300), SR)
    assert sorted(emb.seen_sr) == [SR, 24000]


def test_speaker_similarity_rejects_empty_audio() -> None:
    with pytest.raises(ValueError, match="empty"):
        speaker_similarity(FakeEmbedder(), np.zeros(0, dtype=np.float32), SR, _sine(200), SR)


def test_pairwise_similarity_arrays() -> None:
    emb = FakeEmbedder()
    a, b, c = _sine(200), _sine(200, seconds=0.7), _sine(950)
    scores = pairwise_similarity(emb, [(a, SR, b, SR), (a, SR, c, SR)])
    assert len(scores) == 2
    assert scores[0] == pytest.approx(1.0, abs=1e-3)
    assert scores[1] < 0.5


def test_pairwise_similarity_paths_with_cache(tmp_path: Path) -> None:
    pa, pb, pc = tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "c.wav"
    sf.write(pa, _sine(200), SR)
    sf.write(pb, _sine(200, seconds=0.7), SR)
    sf.write(pc, _sine(950), SR)
    emb = FakeEmbedder()
    scores = pairwise_similarity(emb, [(pa, pb), (str(pa), pc), (pb, pc)])
    assert len(scores) == 3
    assert scores[0] == pytest.approx(1.0, abs=1e-3)
    assert scores[1] < 0.5
    # three distinct files -> three embeddings, even though pa is used twice
    assert emb.calls == 3


def test_pairwise_similarity_bad_pair_raises() -> None:
    with pytest.raises(ValueError, match="pair"):
        pairwise_similarity(FakeEmbedder(), [(1, 2, 3)])  # type: ignore[list-item]


# --------------------------------------------------------------------------- registry


def test_registry_lists_builtin_backends() -> None:
    names = available_speaker_embedders()
    for n in ("wavlm_ecapa", "campplus", "wavlm_xvector", "speechbrain_ecapa"):
        assert n in names


def test_load_unknown_backend_lists_names() -> None:
    with pytest.raises(ValueError, match="wavlm_ecapa"):
        load_speaker_embedder("nope")


def test_register_and_load_custom_backend() -> None:
    def factory(**options: Any) -> FakeEmbedder:
        emb = FakeEmbedder()
        emb.name = options.get("tag", "fake")
        return emb

    register_speaker_embedder("fake_test", factory)
    try:
        emb = load_speaker_embedder("fake_test", tag="x")
        assert isinstance(emb, SpeakerEmbedder)
        assert emb.name == "x"
        with pytest.raises(ValueError, match="already"):
            register_speaker_embedder("fake_test", factory)
        register_speaker_embedder("fake_test", factory, overwrite=True)
    finally:
        speaker._REGISTRY.pop("fake_test", None)


# --------------------------------------------------------------------------- backends: errors only


def test_wavlm_ecapa_requires_paths() -> None:
    with pytest.raises(ValueError, match="unispeech_dir"):
        load_speaker_embedder("wavlm_ecapa")


def test_wavlm_ecapa_missing_unispeech_dir(tmp_path: Path) -> None:
    ckpt = tmp_path / "wavlm_large_finetune.pth"
    ckpt.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="speaker_verification"):
        load_speaker_embedder("wavlm_ecapa", unispeech_dir=tmp_path / "nope", checkpoint=ckpt)


def test_wavlm_ecapa_missing_checkpoint(tmp_path: Path) -> None:
    sv = tmp_path / "UniSpeech" / "downstreams" / "speaker_verification"
    (sv / "models").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="wavlm_large_finetune"):
        load_speaker_embedder(
            "wavlm_ecapa",
            unispeech_dir=tmp_path / "UniSpeech",
            checkpoint=tmp_path / "missing.pth",
        )


def test_wavlm_ecapa_import_failure_is_explained(tmp_path: Path) -> None:
    sv = tmp_path / "UniSpeech" / "downstreams" / "speaker_verification"
    (sv / "models").mkdir(parents=True)
    (sv / "models" / "__init__.py").write_text("")
    (sv / "models" / "ecapa_tdnn.py").write_text("raise ImportError('no s3prl here')\n")
    ckpt = tmp_path / "wavlm_large_finetune.pth"
    ckpt.write_bytes(b"")
    with pytest.raises(ImportError, match="s3prl"):
        load_speaker_embedder("wavlm_ecapa", unispeech_dir=tmp_path / "UniSpeech", checkpoint=ckpt)


def _block_import(monkeypatch: pytest.MonkeyPatch, prefix: str) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == prefix or name.startswith(prefix + "."):
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_campplus_without_modelscope(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_import(monkeypatch, "modelscope")
    with pytest.raises(ImportError, match="modelscope"):
        load_speaker_embedder("campplus")


def test_speechbrain_without_package(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_import(monkeypatch, "speechbrain")
    with pytest.raises(ImportError, match="speechbrain"):
        load_speaker_embedder("speechbrain_ecapa")


def test_wavlm_xvector_offline_without_weights_is_explained(tmp_path: Path) -> None:
    # HF is offline in tests (conftest); a non-existent local dir must give a clear error.
    with pytest.raises(OSError, match="wavlm"):
        load_speaker_embedder("wavlm_xvector", model_id=str(tmp_path / "wavlm-missing"))
