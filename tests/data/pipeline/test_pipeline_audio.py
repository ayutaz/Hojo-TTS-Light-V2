"""Tests for the audio stages (resample, VAD trim, loudness, length)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.data.pipeline.audio import (
    LengthConfig,
    LengthStage,
    LoudnessConfig,
    LoudnessStage,
    ResampleConfig,
    ResampleStage,
    TrimConfig,
    TrimStage,
    integrated_loudness,
    resample,
)
from hojo_jp.data.pipeline.types import Item


@dataclass
class FakeRaw:
    source: str = "fake"
    utt_id: str = "u0"
    speaker_key: str = "spk"
    audio: np.ndarray = field(default_factory=lambda: np.zeros(16000, dtype=np.float32))
    sample_rate: int = 16000
    text: str = "こんにちは"
    text_source: str = "script"
    meta: dict[str, Any] = field(default_factory=dict)


def sine(freq: float, sr: int, seconds: float, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def make_item(audio: np.ndarray, sr: int, utt_id: str = "u0") -> Item:
    return Item.from_raw(FakeRaw(utt_id=utt_id, audio=audio, sample_rate=sr))


def dominant_freq(x: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.fft.rfftfreq(len(x), 1 / sr)[int(np.argmax(spec))])


# --- resample ---------------------------------------------------------------


def test_resample_48k_to_24k_keeps_frequency_and_amplitude() -> None:
    x = sine(1000.0, 48000, 1.0, amp=0.5)
    y = resample(x, 48000, 24000)
    assert y.dtype == np.float32
    assert len(y) == 24000
    assert abs(dominant_freq(y, 24000) - 1000.0) < 2.0
    mid = y[2000:-2000]
    assert abs(np.max(np.abs(mid)) - 0.5) < 0.01


def test_resample_44k1_length_and_identity() -> None:
    x = sine(440.0, 44100, 0.5)
    y = resample(x, 44100, 24000)
    assert len(y) == int(np.ceil(len(x) * 24000 / 44100))
    z = sine(440.0, 24000, 0.5)
    assert resample(z, 24000, 24000) is z


def test_resample_removes_content_above_new_nyquist() -> None:
    x = sine(15000.0, 48000, 1.0, amp=0.5)  # above 12 kHz -> must be filtered, not aliased
    y = resample(x, 48000, 24000)
    assert np.max(np.abs(y[2000:-2000])) < 0.01


def test_resample_stage_records_metrics() -> None:
    item = make_item(sine(500.0, 48000, 1.0), 48000)
    stage = ResampleStage(ResampleConfig.from_mapping({"target_sample_rate": 24000}))
    stage.process([item])
    assert item.sample_rate == 24000
    assert len(item.audio) == 24000
    assert item.orig_sample_rate == 48000
    assert not item.rejected
    assert item.decisions[-1].stage == "resample"


def test_resample_stage_rejects_low_sample_rate_when_configured() -> None:
    item = make_item(sine(500.0, 16000, 1.0), 16000)
    cfg = ResampleConfig.from_mapping({"min_source_sample_rate": 22050})
    ResampleStage(cfg).process([item])
    assert item.rejected
    rej = item.rejection
    assert rej is not None and rej.reason == "low_sample_rate"


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError):
        ResampleConfig.from_mapping({"target_sr": 24000})
    with pytest.raises(ValueError):
        LoudnessConfig.from_mapping({"lufs": -23})


# --- loudness ---------------------------------------------------------------


def test_integrated_loudness_of_full_scale_sine_is_about_minus_3() -> None:
    # ITU-R BS.1770: a 997 Hz sine at 0 dBFS peak reads -3.01 LKFS.
    x = sine(997.0, 48000, 5.0, amp=1.0)
    assert abs(integrated_loudness(x, 48000) - (-3.01)) < 0.1
    y = sine(997.0, 24000, 5.0, amp=0.1)
    assert abs(integrated_loudness(y, 24000) - (-23.01)) < 0.15


def test_integrated_loudness_of_silence_is_minus_inf() -> None:
    assert integrated_loudness(np.zeros(24000, dtype=np.float32), 24000) == float("-inf")


def test_loudness_stage_normalizes_to_target() -> None:
    item = make_item(sine(997.0, 24000, 3.0, amp=0.02), 24000)
    cfg = LoudnessConfig.from_mapping({"target_lufs": -23.0, "max_peak_dbfs": -1.0})
    LoudnessStage(cfg).process([item])
    assert not item.rejected
    assert abs(integrated_loudness(item.audio, 24000) - (-23.0)) < 0.1
    assert item.metrics["loudness.input_lufs"] < -35
    assert item.metrics["loudness.gain_db"] > 10


def test_loudness_stage_respects_peak_ceiling() -> None:
    # A spiky signal: reaching -23 LUFS would push its peak above -1 dBFS.
    x = sine(997.0, 24000, 3.0, amp=0.01)
    x[1000] = 0.9
    item = make_item(x, 24000)
    cfg = LoudnessConfig.from_mapping({"target_lufs": -16.0, "max_peak_dbfs": -1.0})
    LoudnessStage(cfg).process([item])
    assert np.max(np.abs(item.audio)) <= 10 ** (-1.0 / 20) + 1e-6
    assert item.metrics["loudness.peak_limited"] is True


def test_loudness_stage_rejects_silence() -> None:
    item = make_item(np.zeros(24000, dtype=np.float32), 24000)
    LoudnessStage(LoudnessConfig.from_mapping({})).process([item])
    rej = item.rejection
    assert rej is not None and rej.reason == "silent"


def test_loudness_stage_records_peak_before_norm() -> None:
    item = make_item(sine(997.0, 24000, 2.0, amp=0.25), 24000)
    LoudnessStage(LoudnessConfig.from_mapping({})).process([item])
    assert abs(item.metrics["loudness.peak_before_norm"] - 0.25) < 1e-3


# --- trimming ---------------------------------------------------------------


def padded_tone(sr: int = 24000) -> np.ndarray:
    rng = np.random.default_rng(0)
    lead = (1e-4 * rng.standard_normal(sr)).astype(np.float32)  # 1.0 s near-silence
    tone = sine(300.0, sr, 2.0, amp=0.3)
    tail = (1e-4 * rng.standard_normal(sr // 2)).astype(np.float32)  # 0.5 s
    return np.concatenate([lead, tone, tail])


def test_energy_trim_removes_leading_and_trailing_silence() -> None:
    item = make_item(padded_tone(), 24000)
    cfg = TrimConfig.from_mapping({"method": "energy", "margin_sec": 0.1})
    TrimStage(cfg).process([item])
    assert not item.rejected
    assert 2.1 <= item.duration <= 2.35
    assert item.metrics["trim.leading_sec"] == pytest.approx(0.9, abs=0.06)
    assert item.metrics["trim.trailing_sec"] == pytest.approx(0.4, abs=0.06)


def test_energy_trim_rejects_all_silence() -> None:
    item = make_item(np.zeros(24000, dtype=np.float32), 24000)
    TrimStage(TrimConfig.from_mapping({"method": "energy"})).process([item])
    rej = item.rejection
    assert rej is not None and rej.reason == "no_speech"


class EnergyFakeVad:
    """Stands in for the Silero ONNX session: probability = chunk RMS > 0.01."""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls += 1
        x = feeds["input"]
        assert x.shape[1] == 576  # 64 context + 512 samples at 16 kHz
        rms = np.sqrt(np.mean(x[:, 64:] ** 2, axis=1, keepdims=True))
        prob = (rms > 0.01).astype(np.float32)
        return [prob, feeds["state"]]


def test_silero_trim_with_injected_session_batches_items() -> None:
    fake = EnergyFakeVad()
    items = [make_item(padded_tone(), 24000, utt_id=f"u{i}") for i in range(3)]
    items.append(make_item(np.zeros(24000, dtype=np.float32), 24000, utt_id="silent"))
    cfg = TrimConfig.from_mapping({"method": "silero", "margin_sec": 0.1})
    TrimStage(cfg, vad_session=fake).process(items)
    for it in items[:3]:
        assert not it.rejected
        assert 2.05 <= it.duration <= 2.4
    assert items[3].rejection is not None
    # one batched session call per 32 ms chunk, not one per item and chunk
    longest_chunks = int(np.ceil(len(padded_tone(16000)) / 512))
    assert fake.calls <= longest_chunks + 1


SILERO = Path.home() / ".cache" / "hojo_jp" / "models" / "silero_vad.onnx"


@pytest.mark.skipif(not SILERO.is_file(), reason="silero_vad.onnx is not cached")
def test_real_silero_rejects_noise_and_keeps_length_bounds() -> None:
    rng = np.random.default_rng(1)
    noise = (0.001 * rng.standard_normal(24000 * 2)).astype(np.float32)
    item = make_item(noise, 24000)
    cfg = TrimConfig.from_mapping({"method": "silero", "model_path": str(SILERO)})
    TrimStage(cfg).process([item])
    rej = item.rejection
    assert rej is not None and rej.reason == "no_speech"


# --- length -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "reason"),
    [(0.5, "too_short"), (25.0, "too_long"), (3.0, None)],
)
def test_length_stage(seconds: float, reason: str | None) -> None:
    item = make_item(np.zeros(int(24000 * seconds), dtype=np.float32), 24000)
    LengthStage(LengthConfig.from_mapping({"min_sec": 1.0, "max_sec": 20.0})).process([item])
    rej = item.rejection
    if reason is None:
        assert rej is None
        assert item.decisions[-1].ok
    else:
        assert rej is not None and rej.reason == reason
        assert rej.detail["duration"] == pytest.approx(seconds)
