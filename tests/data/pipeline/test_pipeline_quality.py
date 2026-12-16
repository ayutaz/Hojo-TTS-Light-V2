"""Tests of the quality stage (hojo_jp.data.pipeline.quality).

All tests run without network access and without model weights: DNSMOS is exercised
through a fake onnxruntime session. The single test that uses the real ONNX file is
skipped unless the file is already in the default model directory.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.data.pipeline import quality as q
from hojo_jp.data.pipeline.quality import (
    DNSMOS_INPUT_LENGTH,
    DNSMOS_SAMPLE_RATE,
    DnsmosP835,
    QualityConfig,
    QualityStage,
    clipping_stats,
    ensure_dnsmos_model,
    estimate_f0,
    simple_snr_db,
    wada_snr_db,
)
from hojo_jp.data.pipeline.types import Item

SR = 24_000


# ---------------------------------------------------------------------------
# Synthetic signals
# ---------------------------------------------------------------------------


def harmonic(
    sr: int,
    dur: float,
    f0: float | Callable[[np.ndarray], np.ndarray],
    *,
    n_harm: int = 12,
    amp: float = 0.3,
) -> np.ndarray:
    """Harmonic tone with 1/k partial amplitudes and an F0 contour (Hz or callable of t)."""
    t = np.arange(int(sr * dur)) / sr
    f = f0(t) if callable(f0) else np.full_like(t, float(f0))
    phase = 2.0 * np.pi * np.cumsum(f) / sr
    x = np.zeros_like(t)
    for k in range(1, n_harm + 1):
        mask = k * f < 0.45 * sr
        x += np.where(mask, np.sin(k * phase) / k, 0.0)
    return (amp * x / np.max(np.abs(x))).astype(np.float32)


def speech_like(
    sr: int = SR,
    *,
    seed: int = 0,
    f0: float = 130.0,
    syllables: int = 12,
    pause_every: int = 4,
    pause_s: float = 0.25,
    jitter_st: float = 3.0,
    glide_max: float = 0.15,
) -> np.ndarray:
    """Crude speech stand-in: syllable-shaped harmonic bursts with a moving F0 and pauses.

    Each syllable is 0.18 s with a raised-cosine envelope and its own F0 (+-``jitter_st``
    semitones around ``f0`` plus a glide of up to +-``glide_max``). A silent pause follows every
    ``pause_every`` syllables. A -80 dBFS noise floor avoids exact digital zeros.
    """
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    syl = 0.18
    for i in range(syllables):
        base = f0 * 2.0 ** (rng.uniform(-jitter_st, jitter_st) / 12.0)
        glide = rng.uniform(-glide_max, glide_max)

        def contour(t: np.ndarray, base: float = base, glide: float = glide) -> np.ndarray:
            return base * (1.0 + glide * t / syl)

        tone = harmonic(sr, syl, contour, amp=1.0)
        env = np.sin(np.pi * np.arange(tone.size) / tone.size) ** 2
        parts.append((0.3 * rng.uniform(0.6, 1.0) * env * tone).astype(np.float32))
        if (i + 1) % pause_every == 0 and i + 1 < syllables:
            parts.append(np.zeros(int(sr * pause_s), dtype=np.float32))
    x = np.concatenate(parts)
    x += 1e-4 * rng.standard_normal(x.size).astype(np.float32)
    return x.astype(np.float32)


def chord(sr: int, n: int, amp: float) -> np.ndarray:
    """Sustained C-major chord (3 notes x 4 partials) standing in for BGM."""
    t = np.arange(n) / sr
    x = np.zeros(n)
    for f in (261.63, 329.63, 392.0):
        for k in range(1, 5):
            x += np.sin(2 * np.pi * f * k * t) / k
    return (amp * x / np.max(np.abs(x))).astype(np.float32)


def click_train(sr: int, n: int, positions_s: Sequence[float], amp: float) -> np.ndarray:
    """Short decaying noise bursts (4 ms) at the given times, standing in for sound effects."""
    rng = np.random.default_rng(7)
    x = np.zeros(n, dtype=np.float32)
    burst_len = int(0.004 * sr)
    burst = rng.standard_normal(burst_len) * np.exp(-np.arange(burst_len) / (0.001 * sr))
    burst = amp * burst / np.max(np.abs(burst))
    for p in positions_s:
        i = int(p * sr)
        if i + burst_len <= n:
            x[i : i + burst_len] += burst.astype(np.float32)
    return x


def pause_centers(x: np.ndarray, sr: int, *, min_len_s: float = 0.2) -> list[float]:
    """Centres (s) of the near-silent stretches of ``x`` (used to drop clicks into pauses)."""
    quiet = np.abs(x) < 1e-3
    centers: list[float] = []
    start = None
    for i, qv in enumerate(np.append(quiet, False)):
        if qv and start is None:
            start = i
        elif not qv and start is not None:
            if i - start >= min_len_s * sr:
                centers.append((start + i) / 2 / sr)
            start = None
    return centers


def gamma_speech(n: int, seed: int = 0) -> np.ndarray:
    """Samples drawn from the WADA speech model: random sign x Gamma(shape=0.4)."""
    rng = np.random.default_rng(seed)
    g = rng.gamma(0.4, 1.0, n) * rng.choice([-1.0, 1.0], n)
    return (g / np.sqrt(np.mean(g**2))).astype(np.float64)


def make_item(audio: np.ndarray, sr: int = SR, utt_id: str = "u1") -> Item:
    return Item(
        source="test",
        utt_id=utt_id,
        speaker_key="spk",
        text="",
        text_source="script",
        audio=np.asarray(audio, dtype=np.float32),
        sample_rate=sr,
    )


class FakeSession:
    """Stand-in for ``onnxruntime.InferenceSession`` of sig_bak_ovr.onnx."""

    def __init__(self, raw: Sequence[Sequence[float]] | Sequence[float] = (3.0, 3.5, 3.2)):
        arr = np.asarray(raw, dtype=np.float32)
        self.rows = arr.reshape(-1, 3)
        self.calls: list[np.ndarray] = []
        self._next = 0

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = input_feed["input_1"]
        assert x.dtype == np.float32 and x.ndim == 2
        self.calls.append(x.copy())
        out = []
        for _ in range(x.shape[0]):
            out.append(self.rows[min(self._next, len(self.rows) - 1)])
            self._next += 1
        return [np.stack(out)]


def only(**on: bool) -> dict[str, Any]:
    """Config mapping with every check off except the named ones."""
    base: dict[str, Any] = {
        "dnsmos_enabled": False,
        "clipping_enabled": False,
        "snr_enabled": False,
        "bgm_enabled": False,
        "multi_speaker_enabled": False,
    }
    for k, v in on.items():
        base[f"{k}_enabled"] = v
    return base


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_defaults_and_from_mapping() -> None:
    cfg = QualityConfig.from_mapping({})
    assert cfg == QualityConfig()
    assert cfg.enabled is True
    cfg2 = QualityConfig.from_mapping({"min_wada_snr_db": None, "clip_abs_threshold": 0.99})
    assert cfg2.min_wada_snr_db is None and cfg2.clip_abs_threshold == 0.99


def test_config_unknown_key_raises() -> None:
    with pytest.raises(ValueError, match="no_such_key"):
        QualityConfig.from_mapping({"no_such_key": 1})


def test_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        QualityConfig.from_mapping({"clip_plateau_rel": 1.5})
    with pytest.raises(ValueError):
        QualityConfig.from_mapping({"dnsmos_device": "tpu"})
    with pytest.raises(ValueError, match="dnsmos_backend"):
        QualityConfig.from_mapping({"dnsmos_backend": "tensorrt"})
    with pytest.raises(ValueError, match="dnsmos_batch_size"):
        QualityConfig.from_mapping({"dnsmos_batch_size": 0})


def test_config_dnsmos_backend_defaults() -> None:
    cfg = QualityConfig()
    assert cfg.dnsmos_backend == "auto"
    assert cfg.dnsmos_batch_size == 16
    assert cfg.dnsmos_allow_tf32 is False
    assert cfg.dnsmos_device == "auto"


# ---------------------------------------------------------------------------
# DNSMOS P.835
# ---------------------------------------------------------------------------


def _official_poly(sig: float, bak: float, ovr: float) -> tuple[float, float, float]:
    # Coefficients copied from DNSMOS/dnsmos_local.py (is_personalized_MOS=False).
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    return float(p_sig(sig)), float(p_bak(bak)), float(p_ovr(ovr))


def test_dnsmos_polyfit_matches_official() -> None:
    sess = FakeSession((3.0, 3.5, 3.2))
    res = DnsmosP835(sess).score(np.zeros(DNSMOS_SAMPLE_RATE * 10, np.float32) + 0.01, 16_000)
    sig, bak, ovr = _official_poly(3.0, 3.5, 3.2)
    assert res.sig == pytest.approx(sig, abs=1e-6)
    assert res.bak == pytest.approx(bak, abs=1e-6)
    assert res.ovrl == pytest.approx(ovr, abs=1e-6)
    assert (res.sig_raw, res.bak_raw, res.ovrl_raw) == pytest.approx((3.0, 3.5, 3.2), abs=1e-6)


def test_dnsmos_short_audio_is_doubled_like_official() -> None:
    sr = DNSMOS_SAMPLE_RATE
    rng = np.random.default_rng(0)
    audio = (0.1 * rng.standard_normal(3 * sr)).astype(np.float32)  # 3 s
    sess = FakeSession()
    res = DnsmosP835(sess).score(audio, sr)
    # 3 s -> 6 s -> 12 s (np.append(audio, audio) until >= 9.01 s);
    # num_hops = int(floor(12) - 9.01) + 1 = 3, hop = 1 s.
    assert res.num_hops == 3
    segs = np.concatenate(sess.calls, axis=0)
    seg_len = int(DNSMOS_INPUT_LENGTH * sr)
    assert segs.shape == (3, seg_len)
    tiled = np.tile(audio, 4)
    for idx in range(3):
        np.testing.assert_array_equal(segs[idx], tiled[idx * sr : idx * sr + seg_len])


def test_dnsmos_long_audio_hops_and_mean_of_polyfit() -> None:
    sr = DNSMOS_SAMPLE_RATE
    audio = (0.05 * np.random.default_rng(1).standard_normal(20 * sr)).astype(np.float32)
    raws = [(2.0 + 0.1 * i, 3.0, 2.5 + 0.05 * i) for i in range(11)]
    sess = FakeSession(raws)
    res = DnsmosP835(sess).score(audio, sr)
    assert res.num_hops == int(np.floor(20) - DNSMOS_INPUT_LENGTH) + 1 == 11
    # Official quirk: int((idx + 9.01) * 16000) is one sample short for idx = 7..23, so the
    # official loop skips those windows; only the windows starting at 0..6 s are scored.
    used = [i for i in range(11) if int((i + 9.01) * sr) - int(i * sr) == int(9.01 * sr)]
    assert used == list(range(7)) and res.num_segments == 7
    polys = [_official_poly(*raws[i]) for i in used]
    # The official script averages the per-segment *calibrated* values.
    assert res.sig == pytest.approx(np.mean([p[0] for p in polys]), abs=1e-6)
    assert res.ovrl == pytest.approx(np.mean([p[2] for p in polys]), abs=1e-6)
    assert res.ovrl_raw == pytest.approx(np.mean([raws[i][2] for i in used]), abs=1e-6)


def test_dnsmos_resamples_to_16k() -> None:
    audio = speech_like(SR)
    sess = FakeSession()
    DnsmosP835(sess).score(audio, SR)
    seg_len = int(DNSMOS_INPUT_LENGTH * DNSMOS_SAMPLE_RATE)
    assert all(c.shape[1] == seg_len for c in sess.calls)


def test_dnsmos_rejects_low_ovrl_and_records_metrics() -> None:
    cfg = QualityConfig.from_mapping({**only(dnsmos=True), "min_dnsmos_ovrl": 3.0})
    stage = QualityStage(cfg, dnsmos=FakeSession((1.5, 1.5, 1.5)))
    good_stage = QualityStage(cfg, dnsmos=FakeSession((3.8, 4.2, 3.6)))
    bad, good = make_item(speech_like()), make_item(speech_like(), utt_id="u2")
    stage.process([bad])
    good_stage.process([good])
    assert bad.rejection is not None and bad.rejection.reason == "low_dnsmos"
    fail = bad.rejection.detail["failures"][0]
    assert fail["metric"] == "quality.dnsmos_ovrl" and fail["threshold"] == 3.0
    assert not good.rejected
    assert good.metrics["quality.dnsmos_ovrl"] == pytest.approx(_official_poly(3.8, 4.2, 3.6)[2])
    assert "dnsmos" in stage.timings


def test_dnsmos_provider_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        q, "_available_ort_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    assert q.select_ort_providers("auto") == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert q.select_ort_providers("cpu") == ["CPUExecutionProvider"]
    monkeypatch.setattr(q, "_available_ort_providers", lambda: ["CPUExecutionProvider"])
    assert q.select_ort_providers("auto") == ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError):
        q.select_ort_providers("cuda")


def test_missing_model_without_download_raises(tmp_path: Path) -> None:
    cfg = QualityConfig.from_mapping({**only(dnsmos=True), "model_dir": str(tmp_path)})
    stage = QualityStage(cfg)
    with pytest.raises(FileNotFoundError, match="ensure_dnsmos_model"):
        stage.process([make_item(speech_like())])


def test_ensure_dnsmos_model_uses_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "dnsmos" / "sig_bak_ovr.onnx"
    target.parent.mkdir()
    target.write_bytes(b"fake-model")
    sha = hashlib.sha256(b"fake-model").hexdigest()

    def no_network(url: str, dest: Path) -> None:
        raise AssertionError("must not download")

    monkeypatch.setattr(q, "_download_file", no_network)
    assert ensure_dnsmos_model(tmp_path, sha256=sha) == target
    with pytest.raises(ValueError, match="sha256"):
        ensure_dnsmos_model(tmp_path, sha256="0" * 64)


def test_ensure_dnsmos_model_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_download(url: str, dest: Path) -> None:
        seen.append(url)
        dest.write_bytes(b"payload")

    monkeypatch.setattr(q, "_download_file", fake_download)
    sha = hashlib.sha256(b"payload").hexdigest()
    path = ensure_dnsmos_model(tmp_path, sha256=sha)
    assert path.read_bytes() == b"payload" and seen == [q.DNSMOS_URL]
    assert not list(path.parent.glob("*.part"))


def test_default_url_and_sha_are_pinned() -> None:
    assert "82f1b17e7776a43eee395d0f45bae8abb700ad00" in q.DNSMOS_URL
    assert len(q.DNSMOS_SHA256) == 64


_REAL_MODEL = Path("~/.cache/hojo_jp/models/dnsmos/sig_bak_ovr.onnx").expanduser()


@pytest.mark.skipif(not _REAL_MODEL.is_file(), reason="DNSMOS ONNX not downloaded")
def test_real_dnsmos_model_scores_in_range() -> None:
    model = DnsmosP835.from_path(_REAL_MODEL, device="cpu")
    clean = model.score(speech_like(), SR)
    noisy_audio = speech_like() + 0.1 * np.random.default_rng(0).standard_normal(
        speech_like().size
    ).astype(np.float32)
    noisy = model.score(noisy_audio, SR)
    for v in (clean.sig, clean.bak, clean.ovrl, noisy.bak):
        assert 1.0 <= v <= 5.0
    assert noisy.bak < clean.bak


# ---------------------------------------------------------------------------
# Clipping
# ---------------------------------------------------------------------------


def test_clipping_plateau_detected_after_normalisation() -> None:
    x = speech_like()
    clipped = np.clip(x, -0.12, 0.12) * (0.5 / 0.12)  # clipped, then "loudness normalised"
    st = clipping_stats(clipped.astype(np.float32))
    assert st.abs_ratio == 0.0  # never reaches 0.999: the absolute check alone misses it
    assert st.plateau_ratio > 0.01 and st.plateau_runs > 10


def test_clipping_clean_signals_have_no_plateau() -> None:
    assert clipping_stats(speech_like()).plateau_runs == 0
    t = np.arange(SR * 2) / SR
    for f in (50.0, 440.0, 1000.0):
        assert clipping_stats(np.sin(2 * np.pi * f * t).astype(np.float32)).plateau_runs == 0
    assert clipping_stats(np.zeros(100, np.float32)).plateau_ratio == 0.0


def test_clipping_asymmetric_one_sided() -> None:
    x = speech_like()
    x = np.where(x > 0.1, 0.1, x).astype(np.float32)  # only the positive side clips
    x[-1] = -0.3  # negative peak larger than the positive plateau
    assert clipping_stats(x).plateau_runs > 10


def test_clipping_stage_rejects_and_hard_clip_absolute() -> None:
    x = np.clip(speech_like() * 4.0, -1.0, 1.0).astype(np.float32)
    st = clipping_stats(x)
    assert st.abs_ratio > 0.001
    item = make_item(x)
    QualityStage(QualityConfig.from_mapping(only(clipping=True))).process([item])
    assert item.rejection is not None and item.rejection.reason == "clipping"
    metrics = {f["metric"] for f in item.rejection.detail["failures"]}
    assert {"quality.clip_abs_ratio", "quality.clip_plateau_ratio"} <= metrics


# ---------------------------------------------------------------------------
# SNR
# ---------------------------------------------------------------------------


def test_wada_table_endpoints_match_gamma_model() -> None:
    # At -20 dB the mixture is ~Gaussian: G = log E|n| - E log|n| = log(sqrt(2/pi)) + (gamma + log 2)/2.
    g_gauss = math.log(math.sqrt(2.0 / math.pi)) + (0.5772156649 + math.log(2.0)) / 2.0
    assert q.WADA_G_TABLE[0] == pytest.approx(g_gauss, abs=2e-3)
    # At +100 dB it is the Gamma(0.4) speech model alone: G = log(a) - digamma(a), digamma(0.4) = -2.5613845.
    g_gamma = math.log(0.4) + 2.5613845
    assert q.WADA_G_TABLE[-1] == pytest.approx(g_gamma, abs=0.02)
    assert len(q.WADA_G_TABLE) == 121


@pytest.mark.parametrize("snr", [0.0, 10.0, 20.0, 30.0])
def test_wada_snr_recovers_known_snr(snr: float) -> None:
    n = 200_000
    s = gamma_speech(n, seed=1)
    noise = np.random.default_rng(2).standard_normal(n)
    noise *= np.sqrt(np.mean(s**2) / np.mean(noise**2) / 10 ** (snr / 10))
    assert wada_snr_db(s + noise) == pytest.approx(snr, abs=2.0)


def test_wada_snr_edge_cases() -> None:
    assert wada_snr_db(np.zeros(1000)) is None
    assert wada_snr_db(np.zeros(0)) is None
    assert wada_snr_db(gamma_speech(50_000)) > 60.0


def test_simple_snr_orders_clean_above_noisy() -> None:
    x = speech_like()
    noisy = x + 0.02 * np.random.default_rng(0).standard_normal(x.size).astype(np.float32)
    clean_snr = simple_snr_db(x, SR)
    noisy_snr = simple_snr_db(noisy, SR)
    assert clean_snr is not None and noisy_snr is not None
    assert clean_snr > 40.0 and noisy_snr < 30.0


def test_snr_stage_rejects_noisy_gamma_speech() -> None:
    s = gamma_speech(SR * 3).astype(np.float32) * 0.1
    noise = (0.1 * np.random.default_rng(3).standard_normal(s.size)).astype(np.float32)
    bad, good = make_item(s + noise), make_item(s, utt_id="u2")
    stage = QualityStage(QualityConfig.from_mapping(only(snr=True)))
    stage.process([bad, good])
    assert bad.rejection is not None and bad.rejection.reason == "low_snr"
    assert not good.rejected
    assert good.metrics["quality.wada_snr_db"] > 30.0
    assert "quality.simple_snr_db" in good.metrics


# ---------------------------------------------------------------------------
# BGM / sound effects
# ---------------------------------------------------------------------------


def _bgm_stage() -> QualityStage:
    return QualityStage(QualityConfig.from_mapping(only(bgm=True)))


def test_bgm_clean_speech_passes() -> None:
    for seed in range(3):
        item = make_item(speech_like(seed=seed))
        _bgm_stage().process([item])
        assert not item.rejected, item.metrics


def test_bgm_sustained_chord_is_flagged() -> None:
    x = speech_like()
    item = make_item(x + chord(SR, x.size, amp=0.03))  # about -20 dB under the speech peaks
    _bgm_stage().process([item])
    assert item.rejection is not None and item.rejection.reason == "bgm_suspected"
    assert item.metrics["quality.bgm_valley_tonality_db"] > 10.0
    assert item.metrics["quality.bgm_valley_persistence"] >= 0.85


def test_bgm_pause_free_speech_is_not_bgm_but_chord_under_it_is() -> None:
    # Without pauses the quietest frames are speech (loud valleys, harmonic peaks); only the
    # persistence of the peaks at fixed frequencies separates it from a held chord.
    for seed, f0 in ((0, 130.0), (1, 130.0), (2, 250.0)):
        x = speech_like(seed=seed, f0=f0, pause_every=100)
        clean = make_item(x)
        _bgm_stage().process([clean])
        assert not clean.rejected, clean.metrics
        assert clean.metrics["quality.bgm_valley_rel_db"] > -35.0
        bgm = make_item(x + chord(SR, x.size, amp=0.02), utt_id="u2")
        _bgm_stage().process([bgm])
        assert bgm.rejection is not None and bgm.rejection.reason == "bgm_suspected"
        assert (
            bgm.metrics["quality.bgm_valley_persistence"]
            > clean.metrics["quality.bgm_valley_persistence"]
        )


def test_bgm_white_noise_is_not_bgm() -> None:
    x = speech_like()
    noisy = x + 0.03 * np.random.default_rng(0).standard_normal(x.size).astype(np.float32)
    item = make_item(noisy)
    _bgm_stage().process([item])
    assert not item.rejected, item.metrics  # loud valleys but not tonal -> low_snr's job
    assert item.metrics["quality.bgm_valley_rel_db"] > -35.0


def test_sfx_click_train_in_pauses_is_flagged() -> None:
    x = speech_like(syllables=16, pause_every=2, pause_s=0.3)
    clicks = click_train(SR, x.size, pause_centers(x, SR), amp=0.3)
    item = make_item(x + clicks)
    _bgm_stage().process([item])
    assert item.rejection is not None and item.rejection.reason == "sfx_suspected"
    clean = make_item(x, utt_id="u2")
    _bgm_stage().process([clean])
    assert not clean.rejected, clean.metrics
    assert (
        clean.metrics["quality.sfx_transient_count"] < item.metrics["quality.sfx_transient_count"]
    )


# ---------------------------------------------------------------------------
# Multiple speakers
# ---------------------------------------------------------------------------


def _vibrato(f0: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda t: f0 * (1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t))


def test_estimate_f0_on_harmonic_tones() -> None:
    for f0 in (90.0, 120.0, 250.0, 400.0):
        f, voiced = estimate_f0(harmonic(SR, 1.0, f0), SR)
        assert voiced.mean() > 0.8
        assert np.median(f[voiced]) == pytest.approx(f0, rel=0.03)


def test_multi_speaker_low_then_high_f0_is_flagged() -> None:
    low = harmonic(SR, 2.0, _vibrato(120.0))
    high = harmonic(SR, 2.0, _vibrato(250.0))
    item = make_item(np.concatenate([low, high]))
    QualityStage(QualityConfig.from_mapping(only(multi_speaker=True))).process([item])
    assert item.rejection is not None and item.rejection.reason == "multi_speaker_suspected"
    assert item.metrics["quality.f0_gap_semitones"] > 7.0


def test_multi_speaker_turn_with_wide_within_speaker_f0_is_flagged() -> None:
    # Like the demo clip (male -> female) that a frame-level rule missed: each voice spreads
    # over +-4 semitones with 30 % glides, so the frame-level Otsu separation is only ~0.78
    # (a uniform spread gives 0.75). Medians over 0.5 s blocks average the intonation out.
    kw: dict[str, Any] = {"syllables": 14, "pause_every": 100, "jitter_st": 4.0, "glide_max": 0.3}
    a = speech_like(seed=6, f0=125.0, **kw)
    b = speech_like(seed=7, f0=235.0, **kw)
    f0, voiced = estimate_f0(np.concatenate([a, b]), SR)
    frame_level = q.f0_bimodality(f0, voiced, block_frames=1)
    assert frame_level is not None and frame_level.separation < 0.8
    item = make_item(np.concatenate([a, b]))
    QualityStage(QualityConfig.from_mapping(only(multi_speaker=True))).process([item])
    assert item.rejection is not None and item.rejection.reason == "multi_speaker_suspected"
    assert item.metrics["quality.f0_separation"] > 0.85
    kw["syllables"] = 28
    single = make_item(speech_like(seed=8, f0=180.0, **kw), utt_id="u2")
    QualityStage(QualityConfig.from_mapping(only(multi_speaker=True))).process([single])
    assert not single.rejected, single.metrics


@pytest.mark.parametrize(
    "contour",
    [
        lambda t: 120.0 + 20.0 * t,  # 120 -> 200 Hz glide over 4 s (8.8 semitones)
        lambda t: 250.0 * 2.0 ** (2.0 * np.sin(2 * np.pi * 0.5 * t) / 12.0),  # +-2 st intonation
    ],
)
def test_multi_speaker_single_voice_passes(contour: Callable[[np.ndarray], np.ndarray]) -> None:
    item = make_item(harmonic(SR, 4.0, contour))
    QualityStage(QualityConfig.from_mapping(only(multi_speaker=True))).process([item])
    assert not item.rejected, item.metrics


def test_multi_speaker_embedding_hook() -> None:
    audio = harmonic(SR, 6.0, _vibrato(150.0))
    calls: list[int] = []

    def embed_fn(a16: np.ndarray) -> np.ndarray:
        calls.append(a16.shape[0])
        return np.array([1.0, 0.0]) if len(calls) < 3 else np.array([0.0, 1.0])

    cfg = QualityConfig.from_mapping(
        {**only(multi_speaker=True), "multi_speaker_min_embed_cos": 0.3}
    )
    item = make_item(audio)
    QualityStage(cfg, embed_fn=embed_fn).process([item])
    assert calls == [32_000, 32_000, 32_000]  # three 2 s windows at 16 kHz
    assert item.metrics["quality.spk_embed_min_cos"] == pytest.approx(0.0)
    assert item.rejection is not None and item.rejection.reason == "multi_speaker_suspected"


# ---------------------------------------------------------------------------
# Stage behaviour
# ---------------------------------------------------------------------------


def test_stage_accepts_clean_speech_with_all_checks() -> None:
    stage = QualityStage(QualityConfig(), dnsmos=FakeSession((3.6, 4.0, 3.4)))
    assert stage.name == "quality"
    item = make_item(speech_like())
    stage.process([item])
    assert not item.rejected and item.decisions[-1].ok
    assert item.decisions[-1].stage == "quality"
    for key in ("dnsmos", "clipping", "snr", "bgm", "multi_speaker"):
        assert stage.timings[key] >= 0.0
    assert all(k.startswith("quality.") for k in item.metrics)


def test_stage_records_every_failure_reason_is_first_in_order() -> None:
    x = np.clip(speech_like() * 6.0, -1.0, 1.0).astype(np.float32)
    x = x + chord(SR, x.size, amp=0.05)
    cfg = QualityConfig(min_wada_snr_db=None)
    item = make_item(x)
    QualityStage(cfg, dnsmos=FakeSession((1.2, 1.2, 1.2))).process([item])
    rej = item.rejection
    assert rej is not None
    reasons = [f["reason"] for f in rej.detail["failures"]]
    assert rej.reason == reasons[0] == "clipping"
    assert "low_dnsmos" in reasons
    assert rej.detail["reasons"] == sorted(set(reasons), key=reasons.index)
    for f in rej.detail["failures"]:
        assert {"reason", "metric", "value", "threshold"} <= set(f)


def test_threshold_none_measures_but_does_not_reject() -> None:
    cfg = QualityConfig.from_mapping(
        {**only(dnsmos=True), "min_dnsmos_ovrl": None, "min_dnsmos_sig": None}
    )
    item = make_item(speech_like())
    QualityStage(cfg, dnsmos=FakeSession((1.0, 1.0, 1.0))).process([item])
    assert not item.rejected and "quality.dnsmos_ovrl" in item.metrics


def test_disabled_stage_leaves_items_untouched() -> None:
    item = make_item(speech_like())
    QualityStage(QualityConfig(enabled=False)).process([item])
    assert item.decisions == [] and item.metrics == {}


@pytest.mark.parametrize("sr", [16_000, 22_050, 44_100, 48_000])
def test_stage_runs_at_any_sample_rate(sr: int) -> None:
    item = make_item(speech_like(sr), sr=sr)
    QualityStage(QualityConfig(), dnsmos=FakeSession((3.6, 4.0, 3.4))).process([item])
    assert not item.rejected, item.metrics


def test_empty_and_silent_audio_are_rejected() -> None:
    empty, silent = make_item(np.zeros(0)), make_item(np.zeros(SR), utt_id="u2")
    QualityStage(QualityConfig(), dnsmos=FakeSession()).process([empty, silent])
    assert empty.rejection is not None and empty.rejection.reason == "empty_audio"
    assert silent.rejection is not None and silent.rejection.reason == "empty_audio"


def test_dnsmos_model_is_loaded_lazily_once(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[Path] = []

    def fake_from_path(cls: type[DnsmosP835], path: Path, **kw: Any) -> DnsmosP835:
        loads.append(Path(path))
        return DnsmosP835(FakeSession((3.6, 4.0, 3.4)))

    monkeypatch.setattr(DnsmosP835, "from_path", classmethod(fake_from_path))
    cfg = QualityConfig.from_mapping({**only(dnsmos=True), "dnsmos_model_path": "/x/model.onnx"})
    stage = QualityStage(cfg)
    assert loads == []
    stage.process([make_item(speech_like())])
    stage.process([make_item(speech_like(), utt_id="u2")])
    assert loads == [Path("/x/model.onnx")]


def test_dnsmos_model_gets_backend_batch_and_tf32_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    def fake_from_path(cls: type[DnsmosP835], path: Path, **kw: Any) -> DnsmosP835:
        seen.append(kw)
        return DnsmosP835(FakeSession((3.6, 4.0, 3.4)))

    monkeypatch.setattr(DnsmosP835, "from_path", classmethod(fake_from_path))
    cfg = QualityConfig.from_mapping(
        {
            **only(dnsmos=True),
            "dnsmos_model_path": "/x/model.onnx",
            "dnsmos_backend": "torch",
            "dnsmos_device": "cpu",
            "dnsmos_batch_size": 5,
            "dnsmos_allow_tf32": True,
            "dnsmos_num_threads": 2,
        }
    )
    QualityStage(cfg).process([make_item(speech_like())])
    assert seen == [
        {"device": "cpu", "num_threads": 2, "backend": "torch", "batch_size": 5, "allow_tf32": True}
    ]


class ContentSession:
    """Fake session whose raw scores depend only on each window (batching cannot matter)."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = input_feed["input_1"].astype(np.float64)
        self.batch_sizes.append(int(x.shape[0]))
        a = np.abs(x)
        return [np.stack([1.5 + 20 * a.mean(1), 2 + 5 * a.max(1), 1.8 + 30 * a.mean(1)], axis=1)]


def _mixed_items() -> list[Item]:
    rng = np.random.default_rng(9)
    clipped = np.clip(speech_like() * 6.0, -1.0, 1.0).astype(np.float32)
    clipped = clipped + chord(SR, clipped.size, amp=0.05)
    return [
        make_item(speech_like(), utt_id="clean"),
        make_item(np.zeros(0), utt_id="empty"),
        make_item(clipped, utt_id="clipped"),
        make_item(np.concatenate([speech_like(seed=s) for s in range(6)]), utt_id="long"),
        make_item(np.full(SR, np.nan, np.float32), utt_id="nan"),
        make_item((0.05 * rng.standard_normal(3 * SR)).astype(np.float32), utt_id="noise"),
        make_item(np.zeros(SR), utt_id="silent"),
        make_item(speech_like(22_050, seed=4), sr=22_050, utt_id="sr22k"),
    ]


def test_stage_batches_dnsmos_and_matches_one_by_one() -> None:
    cfg = QualityConfig(dnsmos_batch_size=3, min_dnsmos_ovrl=2.0)
    batched_sess = ContentSession()
    batched_stage = QualityStage(cfg, dnsmos=batched_sess)
    batched = _mixed_items()
    batched_stage.process(batched)
    single_sess = ContentSession()
    single_stage = QualityStage(cfg, dnsmos=single_sess)
    singles = _mixed_items()
    for it in singles:
        single_stage.process([it])
    for b, s in zip(batched, singles, strict=True):
        assert list(b.metrics) == list(s.metrics), b.utt_id  # same keys in the same order
        assert b.metrics == s.metrics, b.utt_id
        assert b.decisions == s.decisions, b.utt_id
    assert all(1 <= n <= 3 for n in batched_sess.batch_sizes)
    assert sum(batched_sess.batch_sizes) == sum(single_sess.batch_sizes)
    # DNSMOS ran once for the whole call (in batches of 3), not once per item.
    assert len(batched_sess.batch_sizes) == -(-sum(batched_sess.batch_sizes) // 3)
    reasons = {it.utt_id: (it.rejection.reason if it.rejection else None) for it in batched}
    assert reasons["empty"] == reasons["silent"] == "empty_audio"
    assert reasons["nan"] == "non_finite_audio"
    assert reasons["clipped"] == "clipping"
    for key in ("resample", "dnsmos", "clipping", "snr", "bgm", "multi_speaker"):
        assert batched_stage.timings[key] >= 0.0


def test_stage_skips_dnsmos_when_no_item_is_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*a: Any, **k: Any) -> Any:
        raise AssertionError("model must not be loaded")

    monkeypatch.setattr(DnsmosP835, "from_path", classmethod(fail))
    cfg = QualityConfig.from_mapping({"dnsmos_model_path": "/x/model.onnx"})
    items = [make_item(np.zeros(0)), make_item(np.zeros(SR), utt_id="u2")]
    stage = QualityStage(cfg)
    stage.process(items)
    stage.process([])
    assert all(it.rejected for it in items)
