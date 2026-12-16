"""Deterministic degradation of reference clips (quality="degraded" prompts).

Every operation is a pure function of its inputs: noise comes from the legacy
``numpy.random.RandomState`` (its stream is frozen across NumPy versions, unlike
``default_rng``), filters are zero-phase Butterworth (``scipy.signal.sosfiltfilt``) and
resampling uses :func:`hojo_jp.eval.audio.resample` (torchaudio, CPU). Output files are
written as 16-bit PCM WAV, which carries no timestamp, so the same clip, preset and seed
give the same bytes and therefore the same ``audio_sha256``.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from hojo_jp.eval.audio import duration_s, load_audio, resample
from hojo_jp.eval.manifest import ReferenceClip

#: Final peak after a preset (avoids PCM clipping; scaling keeps the SNR unchanged).
PEAK_LIMIT = 0.99

#: preset name -> ordered steps ``(operation, kwargs)``.
PRESETS: dict[str, tuple[tuple[str, dict[str, Any]], ...]] = {
    "noise_snr20": (("add_noise", {"snr_db": 20.0}),),
    "noise_snr10": (("add_noise", {"snr_db": 10.0}),),
    "noise_snr5": (("add_noise", {"snr_db": 5.0}),),
    "telephone": (
        ("band_limit", {"low_hz": 300.0, "high_hz": 3400.0}),
        ("resample_roundtrip", {"mid_sr": 8000}),
    ),
    "telephone_noise_snr15": (
        ("band_limit", {"low_hz": 300.0, "high_hz": 3400.0}),
        ("resample_roundtrip", {"mid_sr": 8000}),
        ("add_noise", {"snr_db": 15.0}),
    ),
    "clipping": (("hard_clip", {"ratio": 0.25}),),
}


def _as_f64(wav: np.ndarray) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"expected mono 1-D audio, got shape {arr.shape}")
    return arr


def add_noise(wav: np.ndarray, sr: int, *, snr_db: float, seed: int) -> np.ndarray:
    """Add white Gaussian noise scaled so that 10*log10(P_signal / P_noise) == ``snr_db``.

    Powers are means over the whole clip (silences included). ``sr`` is accepted for a
    uniform signature.
    """
    x = _as_f64(wav)
    p_sig = float(np.mean(x**2)) if x.size else 0.0
    if p_sig <= 0.0:
        raise ValueError("cannot set an SNR on a silent signal")
    noise = np.random.RandomState(seed).standard_normal(x.size)
    noise *= np.sqrt(p_sig / (float(np.mean(noise**2)) * 10.0 ** (snr_db / 10.0)))
    return np.asarray(x + noise, dtype=np.float32)


def band_limit(
    wav: np.ndarray, sr: int, *, low_hz: float, high_hz: float, order: int = 8
) -> np.ndarray:
    """Zero-phase Butterworth band-pass. ``low_hz <= 0`` -> low-pass, ``high_hz >= sr/2`` -> high-pass."""
    from scipy import signal  # optional (eval extra); imported lazily for CI

    nyq = sr / 2.0
    if low_hz >= high_hz:
        raise ValueError(f"low_hz ({low_hz}) must be < high_hz ({high_hz})")
    x = _as_f64(wav)
    has_low = low_hz > 0
    has_high = high_hz < nyq
    if not has_low and not has_high:
        return np.asarray(x, dtype=np.float32)
    if has_low and has_high:
        sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    elif has_high:
        sos = signal.butter(order, high_hz, btype="lowpass", fs=sr, output="sos")
    else:
        sos = signal.butter(order, low_hz, btype="highpass", fs=sr, output="sos")
    return np.asarray(signal.sosfiltfilt(sos, x), dtype=np.float32)


def hard_clip(wav: np.ndarray, *, ratio: float) -> np.ndarray:
    """Clip at ``ratio`` x the input peak (0 < ratio <= 1)."""
    if not 0.0 < ratio <= 1.0:
        raise ValueError("ratio must be in (0, 1]")
    x = _as_f64(wav)
    level = ratio * float(np.max(np.abs(x))) if x.size else 0.0
    return np.asarray(np.clip(x, -level, level), dtype=np.float32)


def resample_roundtrip(wav: np.ndarray, sr: int, *, mid_sr: int) -> np.ndarray:
    """Down-sample to ``mid_sr`` and back; the length is kept equal to the input."""
    x = np.asarray(_as_f64(wav), dtype=np.float32)
    y = resample(resample(x, sr, mid_sr), mid_sr, sr)
    if y.size >= x.size:
        y = y[: x.size]
    else:
        y = np.pad(y, (0, x.size - y.size))
    return np.asarray(y, dtype=np.float32)


def _preset(name: str) -> tuple[tuple[str, dict[str, Any]], ...]:
    if name not in PRESETS:
        raise KeyError(f"unknown degradation preset {name!r} (known: {sorted(PRESETS)})")
    return PRESETS[name]


def apply_preset(wav: np.ndarray, sr: int, preset: str, *, seed: int) -> np.ndarray:
    """Run a preset's steps in order; the i-th noise step uses ``seed + i``. Peak <= 0.99."""
    y = np.asarray(_as_f64(wav), dtype=np.float32)
    for i, (op, kw) in enumerate(_preset(preset)):
        if op == "add_noise":
            y = add_noise(y, sr, seed=seed + i, **kw)
        elif op == "band_limit":
            y = band_limit(y, sr, **kw)
        elif op == "resample_roundtrip":
            y = resample_roundtrip(y, sr, **kw)
        elif op == "hard_clip":
            y = hard_clip(y, **kw)
        else:  # pragma: no cover - guarded by PRESETS
            raise ValueError(f"unknown operation {op!r}")
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > PEAK_LIMIT:
        y = np.asarray(y.astype(np.float64) * (PEAK_LIMIT / peak), dtype=np.float32)
    return y


def degraded_clip(clip: ReferenceClip, preset: str, *, seed: int) -> ReferenceClip:
    """Describe a degraded copy of ``clip`` (audio not written; ``audio_sha256`` is None)."""
    steps = _preset(preset)
    meta: dict[str, Any] = dict(clip.meta)
    meta["degrade"] = {
        "preset": preset,
        "seed": seed,
        "steps": [[op, dict(kw)] for op, kw in steps],
        "source_clip_id": clip.id,
        "source_path": clip.path,
        "source_audio_sha256": clip.audio_sha256,
        "source_quality": clip.quality,
    }
    return replace(
        clip,
        id=f"{clip.id}--{preset}-s{seed}",
        path=f"degraded/{preset}/s{seed}/{clip.id}.wav",
        quality="degraded",
        audio_sha256=None,
        meta=meta,
    )


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize_degraded(
    clip: ReferenceClip,
    preset: str,
    *,
    seed: int,
    src_root: str | Path,
    dst_root: str | Path,
) -> ReferenceClip:
    """Read ``src_root / clip.path``, degrade it and write ``dst_root / <new path>``.

    The source bytes are checked against ``clip.audio_sha256`` when it is set. The
    returned clip has ``audio_sha256`` of the written file. The native sample rate is kept.
    """
    src = Path(src_root) / clip.path
    if clip.audio_sha256 is not None:
        actual = _sha256_bytes(src)
        if actual != clip.audio_sha256:
            raise ValueError(
                f"{src}: sha256 mismatch (manifest {clip.audio_sha256[:12]}…, file {actual[:12]}…)"
            )
    wav, sr = load_audio(src)
    out_wav = apply_preset(wav, sr, preset, seed=seed)
    described = degraded_clip(clip, preset, seed=seed)
    dst = Path(dst_root) / described.path
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), out_wav, sr, format="WAV", subtype="PCM_16")
    return replace(
        described,
        audio_sha256=_sha256_bytes(dst),
        duration_s=duration_s(out_wav, sr),
    )
