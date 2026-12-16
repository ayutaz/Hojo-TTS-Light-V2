"""Tests for hojo_jp.eval.acoustic (synthetic signals only, no model downloads)."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from hojo_jp.eval.acoustic import (
    F0Metrics,
    SignalStats,
    analyze_signal,
    dtw_path,
    duration_ratio,
    extract_f0,
    f0_metrics,
    speech_rate,
)

SR = 16000


def sine(freq: float, dur: float, sr: int = SR, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(round(dur * sr))) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def glide(f_start: float, f_end: float, dur: float, sr: int = SR, amp: float = 0.5) -> np.ndarray:
    """Harmonic-rich tone whose F0 moves geometrically from f_start to f_end."""
    n = int(round(dur * sr))
    f = f_start * (f_end / f_start) ** (np.arange(n) / max(n - 1, 1))
    phase = 2 * np.pi * np.cumsum(f) / sr
    wav = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
    return (amp * wav / np.max(np.abs(wav))).astype(np.float32)


def silence(dur: float, sr: int = SR) -> np.ndarray:
    return np.zeros(int(round(dur * sr)), dtype=np.float32)


def noise(dur: float, sr: int = SR, amp: float = 0.2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amp * rng.standard_normal(int(round(dur * sr)))).astype(np.float32)


# ---------------------------------------------------------------------------
# analyze_signal
# ---------------------------------------------------------------------------


def test_analyze_signal_plain_sine() -> None:
    stats = analyze_signal(sine(220, 1.0), SR)
    assert isinstance(stats, SignalStats)
    assert stats.duration_s == pytest.approx(1.0)
    assert stats.rms_dbfs == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.1)
    assert stats.peak == pytest.approx(0.5, abs=1e-3)
    assert stats.clip_ratio == 0.0
    assert not stats.has_nonfinite
    assert not stats.is_silent
    assert stats.leading_silence_s == pytest.approx(0.0, abs=0.02)
    assert stats.trailing_silence_s == pytest.approx(0.0, abs=0.02)
    assert stats.longest_pause_s == pytest.approx(0.0, abs=0.02)
    assert stats.speech_ratio == pytest.approx(1.0, abs=0.02)


def test_analyze_signal_silences_and_pause() -> None:
    wav = np.concatenate([silence(0.3), sine(220, 1.0), silence(0.5), sine(330, 0.4), silence(0.2)])
    stats = analyze_signal(wav, SR)
    assert stats.duration_s == pytest.approx(2.4)
    assert stats.leading_silence_s == pytest.approx(0.3, abs=0.021)
    assert stats.trailing_silence_s == pytest.approx(0.2, abs=0.021)
    assert stats.longest_pause_s == pytest.approx(0.5, abs=0.041)
    assert stats.speech_ratio == pytest.approx(1.4 / 2.4, abs=0.03)
    assert not stats.is_silent


def test_analyze_signal_all_zero_is_silent() -> None:
    stats = analyze_signal(silence(1.0), SR)
    assert stats.is_silent
    assert stats.speech_ratio == 0.0
    assert stats.peak == 0.0
    assert stats.rms_dbfs <= -100.0
    assert math.isfinite(stats.rms_dbfs)
    assert stats.leading_silence_s == pytest.approx(1.0)
    assert stats.trailing_silence_s == pytest.approx(1.0)
    assert stats.longest_pause_s == 0.0


def test_analyze_signal_quiet_noise_is_silent_below_threshold() -> None:
    quiet = noise(1.0, amp=10 ** (-60 / 20))  # about -60 dBFS
    assert analyze_signal(quiet, SR).is_silent
    assert not analyze_signal(quiet, SR, silence_db=-70.0).is_silent


def test_analyze_signal_empty() -> None:
    stats = analyze_signal(np.zeros(0, dtype=np.float32), SR)
    assert stats.duration_s == 0.0
    assert stats.is_silent
    assert stats.speech_ratio == 0.0


def test_analyze_signal_clipping() -> None:
    wav = np.clip(sine(220, 1.0, amp=2.0), -1.0, 1.0)
    stats = analyze_signal(wav, SR)
    assert stats.peak == pytest.approx(1.0)
    assert stats.clip_ratio > 0.3


def test_analyze_signal_nonfinite_flagged_and_stats_finite() -> None:
    wav = sine(220, 1.0)
    wav[100] = np.nan
    wav[200] = np.inf
    stats = analyze_signal(wav, SR)
    assert stats.has_nonfinite
    assert math.isfinite(stats.rms_dbfs)
    assert math.isfinite(stats.peak)
    assert not stats.is_silent


def test_signal_stats_to_dict_fields() -> None:
    d = analyze_signal(sine(220, 0.5), SR).to_dict()
    assert set(d) == {
        "duration_s",
        "rms_dbfs",
        "peak",
        "clip_ratio",
        "has_nonfinite",
        "is_silent",
        "leading_silence_s",
        "trailing_silence_s",
        "longest_pause_s",
        "speech_ratio",
    }
    assert isinstance(d["has_nonfinite"], bool)


# ---------------------------------------------------------------------------
# extract_f0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [16000, 24000, 44100])
@pytest.mark.parametrize("freq", [80.0, 220.0, 500.0])
def test_extract_f0_pure_tone(sr: int, freq: float) -> None:
    wav = sine(freq, 1.0, sr=sr)
    f0 = extract_f0(wav, sr)
    voiced = f0[f0 > 0]
    assert len(voiced) > 0.9 * len(f0)
    assert np.median(voiced) == pytest.approx(freq, rel=0.01)


def test_extract_f0_harmonic_tone_no_octave_error() -> None:
    f0 = extract_f0(glide(120, 120, 1.0), SR)
    voiced = f0[f0 > 0]
    assert len(voiced) > 0.9 * len(f0)
    assert np.all(np.abs(voiced - 120) < 3)


def test_extract_f0_frame_count_and_hop() -> None:
    wav = sine(200, 1.0)
    assert len(extract_f0(wav, SR, hop_ms=10.0)) == 1 + len(wav) // 160
    assert len(extract_f0(wav, SR, hop_ms=5.0)) == 1 + len(wav) // 80


def test_extract_f0_unvoiced_is_zero() -> None:
    assert np.all(extract_f0(silence(0.5), SR) == 0.0)
    f0 = extract_f0(noise(1.0), SR)
    assert np.all(np.isfinite(f0))
    assert np.mean(f0 == 0.0) > 0.8


def test_extract_f0_tracks_change() -> None:
    wav = np.concatenate([sine(150, 0.5), sine(300, 0.5)])
    f0 = extract_f0(wav, SR)
    n = len(f0)
    assert np.median(f0[5 : n // 2 - 5]) == pytest.approx(150, rel=0.01)
    assert np.median(f0[n // 2 + 5 : n - 5]) == pytest.approx(300, rel=0.01)


def test_extract_f0_empty() -> None:
    f0 = extract_f0(np.zeros(0, dtype=np.float32), SR)
    assert f0.shape == (1,)
    assert f0[0] == 0.0


def test_extract_f0_unknown_method() -> None:
    with pytest.raises(ValueError, match="method"):
        extract_f0(sine(200, 0.2), SR, method="crepe")


def test_extract_f0_harvest_without_pyworld(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyworld", None)
    with pytest.raises(ImportError, match="pyworld"):
        extract_f0(sine(200, 0.2), SR, method="harvest")


# ---------------------------------------------------------------------------
# DTW
# ---------------------------------------------------------------------------


def test_dtw_path_monotone_and_zero_cost() -> None:
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 0.0, 1.0, 2.0, 2.0])
    cost = np.abs(x[:, None] - y[None, :])
    path = dtw_path(cost)
    assert path[0] == (0, 0)
    assert path[-1] == (2, 4)
    for (i0, j0), (i1, j1) in zip(path, path[1:], strict=False):
        assert (i1 - i0, j1 - j0) in {(1, 0), (0, 1), (1, 1)}
    assert sum(cost[i, j] for i, j in path) == 0.0


# ---------------------------------------------------------------------------
# f0_metrics
# ---------------------------------------------------------------------------


def _utterance(stretch_first: float = 1.0, shift_cents: float = 0.0, sr: int = SR) -> np.ndarray:
    k = 2 ** (shift_cents / 1200)
    return np.concatenate(
        [
            silence(0.1, sr),
            glide(140 * k, 220 * k, 0.4 * stretch_first, sr),
            noise(0.15, sr, amp=0.1, seed=1),
            glide(260 * k, 160 * k, 0.4, sr),
            silence(0.15, sr),
            glide(180 * k, 200 * k, 0.3, sr),
            silence(0.1, sr),
        ]
    )


def test_f0_metrics_identical() -> None:
    ref = _utterance()
    m = f0_metrics(ref, SR, ref, SR)
    assert isinstance(m, F0Metrics)
    assert m.f0_rmse_cent == pytest.approx(0.0, abs=1.0)
    assert m.f0_rmse_hz == pytest.approx(0.0, abs=0.5)
    assert m.log_f0_corr == pytest.approx(1.0, abs=1e-3)
    assert m.vuv_error == pytest.approx(0.0, abs=1e-6)
    assert m.mean_f0_diff_hz == pytest.approx(0.0, abs=0.5)
    assert m.n_both_voiced > 50


def test_f0_metrics_pitch_shift() -> None:
    ref = _utterance()
    gen = _utterance(shift_cents=100.0)
    # Same timing, so the linear mapping is exact. (With synthetic harmonic tones the MFCCs
    # encode pitch itself, so DTW would partly "re-align" the shift away.)
    m = f0_metrics(gen, SR, ref, SR, align="none")
    assert m.f0_rmse_cent == pytest.approx(100.0, abs=15.0)
    assert m.mean_f0_diff_cent == pytest.approx(100.0, abs=10.0)
    assert m.mean_f0_diff_hz > 0
    assert m.f0_rmse_cent_centered < 25.0
    assert m.log_f0_corr > 0.95
    # Mean F0 does not depend on the alignment.
    m_dtw = f0_metrics(gen, SR, ref, SR, align="dtw")
    assert m_dtw.mean_f0_diff_cent == pytest.approx(m.mean_f0_diff_cent)


def test_f0_metrics_dtw_beats_linear_on_nonuniform_timing() -> None:
    ref = _utterance()
    gen = _utterance(stretch_first=2.0)
    dtw = f0_metrics(gen, SR, ref, SR, align="dtw")
    lin = f0_metrics(gen, SR, ref, SR, align="none")
    assert dtw.f0_rmse_cent < 40.0
    assert dtw.log_f0_corr > 0.9
    assert dtw.vuv_error < 0.1
    assert lin.f0_rmse_cent > dtw.f0_rmse_cent
    assert lin.vuv_error > dtw.vuv_error


def test_f0_metrics_different_sample_rates() -> None:
    ref = _utterance(sr=SR)
    gen = _utterance(sr=24000)
    m = f0_metrics(gen, 24000, ref, SR)
    assert m.f0_rmse_cent < 20.0
    assert m.vuv_error < 0.05


def test_f0_metrics_no_common_voiced_frames() -> None:
    m = f0_metrics(noise(1.0), SR, _utterance(), SR)
    assert m.n_both_voiced < 5
    assert m.vuv_error > 0.4
    d = m.to_dict()
    assert set(d) >= {
        "f0_rmse_cent",
        "f0_rmse_hz",
        "log_f0_corr",
        "vuv_error",
        "mean_f0_gen_hz",
        "mean_f0_ref_hz",
        "mean_f0_diff_hz",
        "mean_f0_diff_cent",
        "n_aligned",
        "n_both_voiced",
        "align",
    }


def test_f0_metrics_silent_gen_gives_none_in_dict() -> None:
    m = f0_metrics(silence(1.0), SR, _utterance(), SR)
    assert m.n_both_voiced == 0
    assert math.isnan(m.f0_rmse_cent)
    d = m.to_dict()
    assert d["f0_rmse_cent"] is None
    assert d["mean_f0_gen_hz"] is None


def test_f0_metrics_unknown_align() -> None:
    with pytest.raises(ValueError, match="align"):
        f0_metrics(_utterance(), SR, _utterance(), SR, align="soft")


# ---------------------------------------------------------------------------
# duration / rate
# ---------------------------------------------------------------------------


def test_duration_ratio() -> None:
    assert duration_ratio(3.0, 2.0) == pytest.approx(1.5)
    assert math.isnan(duration_ratio(1.0, 0.0))
    with pytest.raises(ValueError):
        duration_ratio(-1.0, 2.0)


def test_speech_rate() -> None:
    assert speech_rate(24, 3.0) == pytest.approx(8.0)
    assert math.isnan(speech_rate(10, 0.0))
    with pytest.raises(ValueError):
        speech_rate(-1, 2.0)
