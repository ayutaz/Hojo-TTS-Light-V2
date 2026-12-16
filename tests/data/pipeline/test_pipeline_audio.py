"""Tests for the audio stages (resample, VAD trim, loudness, length)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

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
    integrated_loudness_batch,
    resample,
    resample_batch,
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


# --- batched resampling -----------------------------------------------------

MIXED_LENGTHS = (0, 1, 7, 1000, 48000 + 17, 3 * 48000 + 5, 30001)


def mixed_signals(sr: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for n in MIXED_LENGTHS:
        n = int(n * sr / 48000)
        x = 0.3 * np.sin(2 * np.pi * 440.0 * np.arange(n) / sr) + 0.1 * rng.standard_normal(n)
        out.append(x.astype(np.float32))
    return out


# measured max |diff| vs resample(): 6.0e-7 (matmul vs conv1d summation order)
RESAMPLE_ATOL = 1e-5


@pytest.mark.parametrize(
    ("orig", "target"),
    [(48000, 24000), (44100, 24000), (16000, 24000), (22050, 24000), (48000, 16000)],
)
@pytest.mark.parametrize("quality", ["kaiser_best", "default"])
@pytest.mark.parametrize("max_batch_samples", [None, 60000])
def test_resample_batch_matches_resample(
    orig: int, target: int, quality: str, max_batch_samples: int | None
) -> None:
    xs = mixed_signals(orig)
    kwargs = {} if max_batch_samples is None else {"max_batch_samples": max_batch_samples}
    got = resample_batch(xs, orig, target, quality=quality, device="cpu", **kwargs)
    assert len(got) == len(xs)
    for x, y in zip(xs, got, strict=True):
        ref = resample(x, orig, target, quality=quality) if x.size else x
        assert isinstance(y, np.ndarray) and y.dtype == np.float32
        assert y.shape == ref.shape
        if y.size:
            assert float(np.max(np.abs(y - ref))) < RESAMPLE_ATOL


def test_resample_batch_identity_and_tensor_output() -> None:
    xs = mixed_signals(24000)
    same = resample_batch(xs, 24000, 24000, device="cpu")
    assert all(a is b for a, b in zip(xs, same, strict=True))
    tensors = resample_batch(xs, 48000, 24000, device="cpu", as_tensor=True)
    arrays = resample_batch(xs, 48000, 24000, device="cpu")
    for t, a in zip(tensors, arrays, strict=True):
        assert isinstance(t, torch.Tensor) and t.dtype == torch.float32
        np.testing.assert_array_equal(t.numpy(), a)
    assert resample_batch([], 48000, 24000) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.gpu
def test_resample_batch_cuda_matches_cpu() -> None:
    xs = mixed_signals(48000)
    cpu = resample_batch(xs, 48000, 24000, device="cpu")
    gpu = resample_batch(xs, 48000, 24000, device="cuda")
    for a, b in zip(cpu, gpu, strict=True):
        assert isinstance(b, np.ndarray)
        if a.size:
            assert float(np.max(np.abs(a - b))) < RESAMPLE_ATOL


def test_resample_stage_groups_sample_rates() -> None:
    srcs = [(48000, 1.3), (44100, 0.7), (24000, 1.0), (48000, 2.2), (16000, 0.5)]
    items = [make_item(sine(300.0 + i, sr, sec), sr, f"u{i}") for i, (sr, sec) in enumerate(srcs)]
    expected = [resample(it.audio, it.sample_rate, 24000) for it in items]
    cfg = ResampleConfig.from_mapping({"device": "cpu", "max_batch_samples": 70000})
    ResampleStage(cfg).process(items)
    for it, ref in zip(items, expected, strict=True):
        assert it.sample_rate == 24000 and not it.rejected
        assert it.audio.dtype == np.float32 and it.audio.shape == ref.shape
        assert float(np.max(np.abs(it.audio - ref))) < RESAMPLE_ATOL
        assert it.metrics["resample.source_sample_rate"] == it.orig_sample_rate


def test_resample_config_rejects_unknown_device() -> None:
    with pytest.raises(ValueError):
        ResampleStage(ResampleConfig.from_mapping({"device": "tpu"}))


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


def loudness_cases(sr: int) -> list[np.ndarray]:
    rng = np.random.default_rng(5)
    cases = [
        sine(997.0, sr, 3.0, amp=0.1),
        (0.05 * rng.standard_normal(int(1.2 * sr))).astype(np.float32),
        sine(200.0, sr, 0.3),  # shorter than one 400 ms block -> -inf
        np.zeros(sr, dtype=np.float32),  # silence -> -inf
        np.zeros(0, dtype=np.float32),
        sine(60.0, sr, 0.4, amp=0.5),  # exactly one block, mostly below the 38 Hz high pass
        # loud speech-like part followed by a long quiet tail: the relative gate matters
        np.concatenate(
            [
                (0.3 * rng.standard_normal(2 * sr)).astype(np.float32),
                (0.003 * rng.standard_normal(6 * sr)).astype(np.float32),
            ]
        ),
        (0.2 * rng.standard_normal(11 * sr)).astype(np.float32),
    ]
    # A tone whose loudest 400 ms block sits just above / just below the -70 LUFS absolute
    # gate (+-1e-5 in amplitude = +-8.7e-5 dB): find the gain where the reference flips.
    base = np.sin(2 * np.pi * 997.0 * np.arange(2 * sr) / sr) * 10 ** (-67 / 20)
    lo, hi = 0.5, 2.0  # finite at hi, -inf at lo

    def finite(g: float) -> bool:
        return integrated_loudness((base * g).astype(np.float32), sr) > float("-inf")

    assert finite(hi) and not finite(lo)
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if finite(mid) else (mid, hi)
    cases.append((base * hi * (1 + 1e-5)).astype(np.float32))
    cases.append((base * lo * (1 - 1e-5)).astype(np.float32))
    return cases


@pytest.mark.parametrize("sr", [16000, 24000, 44100, 48000])
@pytest.mark.parametrize("method", ["lfilter", "fft"])
def test_integrated_loudness_batch_matches_reference(sr: int, method: str) -> None:
    cases = loudness_cases(sr)
    got = integrated_loudness_batch(cases, sr, device="cpu", method=method)
    ref = [integrated_loudness(x, sr) for x in cases]
    assert ref[-2] > -70.1 and ref[-1] == float("-inf")  # the gate cases bracket -70
    assert got[2] == got[3] == got[4] == float("-inf")
    for g, r in zip(got, ref, strict=True):
        if r == float("-inf"):
            assert g == r
        else:
            # measured max |diff|: lfilter 5e-15 dB, fft 9e-12 dB (0.5 s impulse response)
            assert abs(g - r) < 1e-6


def test_integrated_loudness_batch_bounds_memory() -> None:
    cases = loudness_cases(24000)
    a = integrated_loudness_batch(cases, 24000, method="fft", max_batch_samples=50000)
    b = integrated_loudness_batch(cases, 24000, method="fft")
    assert a == pytest.approx(b, abs=1e-9)
    assert integrated_loudness_batch([], 24000) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.gpu
def test_integrated_loudness_batch_cuda_matches_reference() -> None:
    cases = loudness_cases(24000)
    got = integrated_loudness_batch(cases, 24000, device="cuda")
    for g, x in zip(got, cases, strict=True):
        r = integrated_loudness(x, 24000)
        assert g == r if r == float("-inf") else abs(g - r) < 1e-6


def test_loudness_stage_batches_mixed_sample_rates() -> None:
    srcs = [(24000, 0.02), (16000, 0.2), (24000, 0.0), (48000, 0.05), (24000, 0.3)]
    items = [make_item(sine(997.0, sr, 2.0, amp=a), sr, f"u{i}") for i, (sr, a) in enumerate(srcs)]
    expected = [integrated_loudness(it.audio, it.sample_rate) for it in items]
    LoudnessStage(LoudnessConfig.from_mapping({"device": "cpu"})).process(items)
    for it, lufs in zip(items, expected, strict=True):
        if lufs == float("-inf"):
            rej = it.rejection
            assert rej is not None and rej.reason == "silent"
            assert it.metrics["loudness.input_lufs"] is None
        else:
            assert not it.rejected
            assert it.metrics["loudness.input_lufs"] == pytest.approx(lufs, abs=1e-9)
            assert abs(integrated_loudness(it.audio, it.sample_rate) - (-23.0)) < 0.1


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


class EnergyFakeTorchVad:
    """Stands in for SileroVadTorch: probability = chunk RMS > 0.01, one call per batch."""

    def __init__(self) -> None:
        self.calls = 0

    def speech_probs(self, audios_16k: Any) -> list[np.ndarray]:
        self.calls += 1
        out = []
        for a in audios_16k:
            assert isinstance(a, torch.Tensor)  # resampled on the model's device
            x = a.cpu().numpy()
            n = int(np.ceil(len(x) / 512))
            pad = np.zeros(n * 512, dtype=np.float32)
            pad[: len(x)] = x
            rms = np.sqrt(np.mean(pad.reshape(n, 512) ** 2, axis=1))
            out.append((rms > 0.01).astype(np.float32))
        return out


def test_trim_config_validates_backend() -> None:
    assert TrimConfig.from_mapping({}).backend == "auto"
    with pytest.raises(ValueError):
        TrimConfig.from_mapping({"backend": "tensorrt"})


def test_silero_trim_torch_backend_with_injected_model() -> None:
    fake = EnergyFakeTorchVad()
    items = [make_item(padded_tone(), 24000, utt_id=f"u{i}") for i in range(3)]
    items.append(make_item(np.zeros(24000, dtype=np.float32), 24000, utt_id="silent"))
    items.append(make_item(padded_tone(48000), 48000, utt_id="u48"))
    cfg = TrimConfig.from_mapping({"method": "silero", "margin_sec": 0.1, "backend": "torch"})
    TrimStage(cfg, vad_model=fake).process(items)
    for it in [*items[:3], items[4]]:
        assert not it.rejected
        assert 2.05 <= it.duration <= 2.4
    assert items[3].rejection is not None
    assert fake.calls == 1  # the whole batch in one call


SILERO = Path.home() / ".cache" / "hojo_jp" / "models" / "silero_vad.onnx"


@pytest.mark.skipif(not SILERO.is_file(), reason="silero_vad.onnx is not cached")
def test_real_silero_torch_and_onnxruntime_agree() -> None:
    def items() -> list[Item]:
        rng = np.random.default_rng(2)
        out = []
        for i, sr in enumerate((24000, 48000, 16000, 24000)):
            t = np.arange(int(sr * 3.0)) / sr
            voiced = np.sin(2 * np.pi * 140 * t) + 0.5 * np.sin(2 * np.pi * 280 * t)
            voiced *= (np.sin(2 * np.pi * 2.0 * t) > -0.2) * (t > 0.8 + 0.1 * i) * (t < 2.5)
            x = 0.2 * voiced + 0.002 * rng.standard_normal(t.size)
            out.append(make_item(x.astype(np.float32), sr, f"u{i}"))
        return out

    a, b = items(), items()
    base = {"method": "silero", "model_path": str(SILERO), "device": "cpu"}
    TrimStage(TrimConfig.from_mapping({**base, "backend": "onnxruntime"})).process(a)
    TrimStage(TrimConfig.from_mapping({**base, "backend": "torch"})).process(b)
    for x, y in zip(a, b, strict=True):
        assert x.rejected == y.rejected
        assert x.metrics == y.metrics
        np.testing.assert_array_equal(x.audio, y.audio)
    assert sum(not x.rejected for x in a) >= 3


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
