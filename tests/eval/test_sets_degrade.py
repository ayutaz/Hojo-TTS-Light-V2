"""Deterministic degradation of reference clips (noise / band limit / clipping / resampling)."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.eval.manifest import ReferenceClip
from hojo_jp.eval.sets.degrade import (
    PRESETS,
    add_noise,
    apply_preset,
    band_limit,
    degraded_clip,
    hard_clip,
    materialize_degraded,
    resample_roundtrip,
)

SR = 16000


requires_scipy = pytest.mark.skipif(
    importlib.util.find_spec("scipy") is None, reason="scipy (eval extra) not installed"
)


def _tone(freq: float, sr: int = SR, dur: float = 1.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * dur)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _speechlike(sr: int = SR, dur: float = 1.0) -> np.ndarray:
    rng = np.random.RandomState(0)
    return (0.2 * rng.standard_normal(int(sr * dur))).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


# --------------------------------------------------------------------------- noise


@pytest.mark.parametrize("snr_db", [0.0, 5.0, 10.0, 20.0, 40.0])
def test_add_noise_hits_requested_snr(snr_db: float) -> None:
    clean = _speechlike()
    noisy = add_noise(clean, SR, snr_db=snr_db, seed=3)
    noise = noisy.astype(np.float64) - clean.astype(np.float64)
    measured = 10 * np.log10(np.mean(clean.astype(np.float64) ** 2) / np.mean(noise**2))
    assert measured == pytest.approx(snr_db, abs=0.01)
    assert noisy.dtype == np.float32
    assert noisy.shape == clean.shape


def test_add_noise_is_deterministic_and_does_not_mutate_input() -> None:
    clean = _speechlike()
    before = clean.copy()
    a = add_noise(clean, SR, snr_db=10, seed=1)
    b = add_noise(clean, SR, snr_db=10, seed=1)
    c = add_noise(clean, SR, snr_db=10, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.array_equal(clean, before)


def test_add_noise_rejects_silence() -> None:
    with pytest.raises(ValueError):
        add_noise(np.zeros(100, np.float32), SR, snr_db=10, seed=0)


# --------------------------------------------------------------------------- band limit


@requires_scipy
def test_band_limit_telephone_band() -> None:
    passed = band_limit(_tone(1000), SR, low_hz=300, high_hz=3400)
    low = band_limit(_tone(80), SR, low_hz=300, high_hz=3400)
    high = band_limit(_tone(6000), SR, low_hz=300, high_hz=3400)
    ref = _rms(_tone(1000))
    assert _rms(passed) / ref > 0.9
    assert _rms(low) / ref < 0.05
    assert _rms(high) / ref < 0.05
    assert passed.dtype == np.float32
    assert passed.shape == (SR,)


@requires_scipy
def test_band_limit_lowpass_only_when_low_is_zero() -> None:
    kept = band_limit(_tone(50), SR, low_hz=0, high_hz=4000)
    cut = band_limit(_tone(7000), SR, low_hz=0, high_hz=4000)
    assert _rms(kept) / _rms(_tone(50)) > 0.9
    assert _rms(cut) / _rms(_tone(7000)) < 0.05


@requires_scipy
def test_band_limit_validates_range() -> None:
    with pytest.raises(ValueError):
        band_limit(_tone(1000), SR, low_hz=3400, high_hz=300)


# --------------------------------------------------------------------------- clip / resample


def test_hard_clip_relative_to_peak() -> None:
    x = _tone(440, amp=0.8)
    y = hard_clip(x, ratio=0.25)
    assert float(np.max(np.abs(y))) == pytest.approx(0.2, abs=1e-6)
    with pytest.raises(ValueError):
        hard_clip(x, ratio=0.0)


def test_resample_roundtrip_keeps_length_and_drops_high_band() -> None:
    hi = resample_roundtrip(_tone(6000), SR, mid_sr=8000)
    lo = resample_roundtrip(_tone(1000), SR, mid_sr=8000)
    assert hi.shape == (SR,)
    assert _rms(hi) / _rms(_tone(6000)) < 0.1
    assert _rms(lo) / _rms(_tone(1000)) > 0.9


# --------------------------------------------------------------------------- presets


def test_presets_include_required_names() -> None:
    assert {"noise_snr10", "telephone"} <= set(PRESETS)


@requires_scipy
@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_apply_preset_is_deterministic_and_bounded(preset: str) -> None:
    x = _speechlike() * 4  # deliberately near full scale
    a = apply_preset(x, SR, preset, seed=5)
    b = apply_preset(x, SR, preset, seed=5)
    assert np.array_equal(a, b)
    assert a.shape == x.shape
    assert a.dtype == np.float32
    assert float(np.max(np.abs(a))) <= 0.99 + 1e-6


def test_apply_preset_unknown_name() -> None:
    with pytest.raises(KeyError):
        apply_preset(_speechlike(), SR, "no_such_preset", seed=0)


# --------------------------------------------------------------------------- clips


def _clip() -> ReferenceClip:
    return ReferenceClip(
        id="jvs001-VOICEACTRESS100_001",
        speaker="jvs001",
        gender="M",
        source="jvs_ver1",
        path="jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav",
        text="テストです。",
        duration_s=1.0,
        duration_bucket="short",
        quality="studio",
        audio_sha256="ab" * 32,
        meta={"utterance_id": "VOICEACTRESS100_001"},
    )


def test_degraded_clip_metadata() -> None:
    src = _clip()
    d = degraded_clip(src, "telephone", seed=7)
    assert d.id == f"{src.id}--telephone-s7"
    assert d.quality == "degraded"
    assert d.audio_sha256 is None
    assert (d.speaker, d.gender, d.text, d.source) == (
        src.speaker,
        src.gender,
        src.text,
        src.source,
    )
    assert d.duration_bucket == src.duration_bucket
    assert d.path == f"degraded/telephone/s7/{src.id}.wav"
    deg = d.meta["degrade"]
    assert deg["preset"] == "telephone"
    assert deg["seed"] == 7
    assert deg["source_clip_id"] == src.id
    assert deg["source_audio_sha256"] == src.audio_sha256
    assert deg["source_quality"] == "studio"
    assert deg["steps"]
    assert d.meta["utterance_id"] == "VOICEACTRESS100_001"


def test_degraded_clip_unknown_preset() -> None:
    with pytest.raises(KeyError):
        degraded_clip(_clip(), "nope", seed=0)


def _materialize_src(tmp_path: Path) -> tuple[Path, ReferenceClip]:
    src_root = tmp_path / "src"
    base = _clip()
    audio = src_root / base.path
    audio.parent.mkdir(parents=True)
    sf.write(str(audio), _speechlike(sr=24000), 24000, subtype="PCM_16")
    sha = hashlib.sha256(audio.read_bytes()).hexdigest()
    return src_root, ReferenceClip(**{**base.to_dict(), "audio_sha256": sha})


@pytest.mark.parametrize("preset", ["noise_snr10", "telephone"])
@requires_scipy
def test_materialize_is_byte_identical_for_same_seed(tmp_path: Path, preset: str) -> None:
    src_root, clip = _materialize_src(tmp_path)
    a = materialize_degraded(clip, preset, seed=3, src_root=src_root, dst_root=tmp_path / "a")
    b = materialize_degraded(clip, preset, seed=3, src_root=src_root, dst_root=tmp_path / "b")
    fa = (tmp_path / "a" / a.path).read_bytes()
    fb = (tmp_path / "b" / b.path).read_bytes()
    assert fa == fb
    assert a == b
    assert a.audio_sha256 == hashlib.sha256(fa).hexdigest()
    assert a.quality == "degraded"
    info = sf.info(str(tmp_path / "a" / a.path))
    assert info.samplerate == 24000
    assert a.duration_s == pytest.approx(1.0)


@requires_scipy
def test_materialize_seed_changes_noise_bytes(tmp_path: Path) -> None:
    src_root, clip = _materialize_src(tmp_path)
    a = materialize_degraded(
        clip, "noise_snr10", seed=1, src_root=src_root, dst_root=tmp_path / "o"
    )
    b = materialize_degraded(
        clip, "noise_snr10", seed=2, src_root=src_root, dst_root=tmp_path / "o"
    )
    assert a.audio_sha256 != b.audio_sha256


@requires_scipy
def test_materialize_refuses_changed_source(tmp_path: Path) -> None:
    src_root, clip = _materialize_src(tmp_path)
    bad = ReferenceClip(**{**clip.to_dict(), "audio_sha256": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):
        materialize_degraded(bad, "telephone", seed=0, src_root=src_root, dst_root=tmp_path / "o")
