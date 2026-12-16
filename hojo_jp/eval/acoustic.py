"""Signal-level and prosodic metrics: level/silence statistics, F0 extraction and F0 comparison.

Everything here runs on numpy / scipy / torchaudio only (no model weights), so it is safe for CI.

Conventions
-----------
* Audio is mono float32 in [-1, 1]; multi-channel input is averaged with
  :func:`hojo_jp.eval.audio.to_mono`.
* Silence: a frame is *silent* when its RMS level is below an **absolute** threshold
  ``silence_db`` in dBFS (0 dBFS = full-scale amplitude 1.0). An absolute threshold (instead
  of one relative to the loudest frame) is used so that an all-quiet output is reported as
  silent instead of having its noise floor treated as speech.
* F0: unvoiced frames are ``0.0`` (never NaN), voiced frames carry F0 in Hz. Frame ``i`` is
  centred at sample ``i * hop`` (``hop = round(sr * hop_ms / 1000)``), so an input of ``n``
  samples gives ``1 + n // hop`` frames.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from hojo_jp.eval.audio import resample, to_mono

DB_FLOOR = -120.0
"""Lowest level reported in dBFS (digital silence maps here instead of -inf)."""

CLIP_THRESHOLD = 0.999
"""Samples whose absolute value reaches this are counted as clipped."""

ANALYSIS_SR = 16000
"""Sample rate both signals are resampled to inside :func:`f0_metrics`."""

F0_METHODS = ("yin", "harvest")
ALIGN_METHODS = ("dtw", "none")


def _clean(wav: np.ndarray) -> tuple[np.ndarray, bool]:
    """Mono float64 copy with NaN/Inf replaced by 0, plus whether any were present."""
    x = np.asarray(to_mono(np.asarray(wav)), dtype=np.float64)
    finite = np.isfinite(x)
    if finite.all():
        return x, False
    return np.where(finite, x, 0.0), True


def _to_db(power: np.ndarray | float) -> np.ndarray:
    """Mean-square power -> dBFS, floored at :data:`DB_FLOOR`."""
    p = np.maximum(np.asarray(power, dtype=np.float64), 10 ** (DB_FLOOR / 10))
    return np.asarray(10.0 * np.log10(p))


# ---------------------------------------------------------------------------
# Signal statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SignalStats:
    """Level / silence statistics of one waveform (see :func:`analyze_signal`)."""

    duration_s: float
    rms_dbfs: float
    peak: float
    clip_ratio: float
    has_nonfinite: bool
    is_silent: bool
    leading_silence_s: float
    trailing_silence_s: float
    longest_pause_s: float
    speech_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_signal(
    wav: np.ndarray, sr: int, *, silence_db: float = -40.0, frame_ms: float = 20.0
) -> SignalStats:
    """Compute level and silence statistics.

    The waveform is cut into non-overlapping frames of ``frame_ms`` (the last one may be
    shorter). A frame is *speech* when its RMS level is at least ``silence_db`` **dBFS
    (absolute, full scale = 1.0)**, otherwise it is *silent*.

    * ``rms_dbfs``: RMS of the whole signal in dBFS, floored at -120.
    * ``peak``: max absolute sample; ``clip_ratio``: fraction of samples with
      ``|x| >= 0.999``.
    * ``has_nonfinite``: any NaN/Inf sample. Such samples are treated as 0 for every
      other statistic.
    * ``is_silent``: no frame reaches ``silence_db``. Then ``leading_silence_s`` and
      ``trailing_silence_s`` both equal the duration, and ``longest_pause_s`` is 0.
    * ``leading_silence_s`` / ``trailing_silence_s``: silence before the first / after the
      last speech frame. ``longest_pause_s``: longest run of silent frames strictly between
      the first and last speech frames.
    * ``speech_ratio``: speech frames / all frames.
    """
    if sr <= 0:
        raise ValueError(f"sample rate must be positive, got {sr}")
    x, has_nonfinite = _clean(wav)
    n = len(x)
    duration = n / sr
    if n == 0:
        return SignalStats(0.0, DB_FLOOR, 0.0, 0.0, has_nonfinite, True, 0.0, 0.0, 0.0, 0.0)

    absx = np.abs(x)
    peak = float(absx.max())
    clip_ratio = float(np.mean(absx >= CLIP_THRESHOLD))
    rms_dbfs = float(_to_db(np.mean(x * x)))

    frame = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = -(-n // frame)
    padded = np.zeros(n_frames * frame)
    padded[:n] = x * x
    counts = np.full(n_frames, float(frame))
    counts[-1] = n - (n_frames - 1) * frame
    frame_db = _to_db(padded.reshape(n_frames, frame).sum(axis=1) / counts)
    speech = frame_db >= silence_db

    if not speech.any():
        return SignalStats(
            duration_s=duration,
            rms_dbfs=rms_dbfs,
            peak=peak,
            clip_ratio=clip_ratio,
            has_nonfinite=has_nonfinite,
            is_silent=True,
            leading_silence_s=duration,
            trailing_silence_s=duration,
            longest_pause_s=0.0,
            speech_ratio=0.0,
        )

    first = int(np.argmax(speech))
    last = n_frames - 1 - int(np.argmax(speech[::-1]))
    leading = first * frame / sr
    trailing = max(0.0, duration - min(n, (last + 1) * frame) / sr)
    longest_run = 0
    run = 0
    for is_speech in speech[first : last + 1]:
        run = 0 if is_speech else run + 1
        longest_run = max(longest_run, run)
    return SignalStats(
        duration_s=duration,
        rms_dbfs=rms_dbfs,
        peak=peak,
        clip_ratio=clip_ratio,
        has_nonfinite=has_nonfinite,
        is_silent=False,
        leading_silence_s=leading,
        trailing_silence_s=trailing,
        longest_pause_s=longest_run * frame / sr,
        speech_ratio=float(speech.mean()),
    )


# ---------------------------------------------------------------------------
# F0 extraction
# ---------------------------------------------------------------------------


def _hop_samples(sr: int, hop_ms: float) -> int:
    hop = int(round(sr * hop_ms / 1000.0))
    if hop <= 0:
        raise ValueError(f"hop_ms={hop_ms} gives an empty hop at sr={sr}")
    return hop


def _yin(
    x: np.ndarray,
    sr: int,
    *,
    fmin: float,
    fmax: float,
    hop: int,
    threshold: float,
    silence_db: float,
) -> np.ndarray:
    """Vectorised YIN (de Cheveigné & Kawahara 2002) with an energy gate.

    A frame is voiced when the cumulative-mean-normalised difference function dips below
    ``threshold`` somewhere in ``[sr/fmax, sr/fmin]`` and the frame level is at least
    ``silence_db`` dBFS; the period is the first local minimum after the dip, refined by
    parabolic interpolation.
    """
    n_out = 1 + len(x) // hop
    tau_min = max(2, int(math.floor(sr / fmax)))
    tau_max = int(math.ceil(sr / fmin))
    win = tau_max  # integration window
    frame_len = win + tau_max + 1

    pad_left = frame_len // 2
    padded = np.concatenate([np.zeros(pad_left), x, np.zeros(frame_len + hop)])
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_len)[::hop][:n_out]
    frames = frames - frames.mean(axis=1, keepdims=True)

    level_db = _to_db(np.mean(frames * frames, axis=1))

    nfft = 1 << int(math.ceil(math.log2(frame_len + win)))
    spec = np.fft.rfft(frames, nfft, axis=1)
    head = np.fft.rfft(frames[:, :win], nfft, axis=1)
    corr = np.fft.irfft(np.conj(head) * spec, nfft, axis=1)[:, : tau_max + 2]

    csum = np.concatenate([np.zeros((len(frames), 1)), np.cumsum(frames * frames, axis=1)], axis=1)
    taus = np.arange(tau_max + 2)
    energy_tau = csum[:, taus + win] - csum[:, taus]
    energy_0 = energy_tau[:, :1]
    diff = np.maximum(energy_0 + energy_tau - 2.0 * corr, 0.0)
    diff[:, 0] = 0.0

    running = np.cumsum(diff[:, 1:], axis=1)
    cmnd = np.ones_like(diff)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = diff[:, 1:] * taus[1:] / running
    cmnd[:, 1:] = np.where(running > 1e-12, ratio, 1.0)

    search = cmnd[:, tau_min : tau_max + 1]
    below = search < threshold
    has_dip = below.any(axis=1)
    first_dip = np.argmax(below, axis=1)
    # First local minimum at or after the first dip below the threshold.
    nxt = cmnd[:, tau_min + 1 : tau_max + 2]
    is_local_min = search <= nxt
    idx = np.arange(search.shape[1])[None, :]
    candidate = is_local_min & (idx >= first_dip[:, None])
    candidate[:, -1] = True
    best = np.argmax(candidate, axis=1) + tau_min

    rows = np.arange(len(frames))
    left = cmnd[rows, best - 1]
    mid = cmnd[rows, best]
    right = cmnd[rows, best + 1]
    denom = left - 2.0 * mid + right
    with np.errstate(divide="ignore", invalid="ignore"):
        shift = np.where(np.abs(denom) > 1e-12, 0.5 * (left - right) / denom, 0.0)
    period = best + np.clip(shift, -1.0, 1.0)

    voiced = has_dip & (level_db >= silence_db)
    f0 = np.where(voiced, sr / np.maximum(period, 1e-9), 0.0)
    f0[(f0 < fmin * 0.95) | (f0 > fmax * 1.05)] = 0.0
    return np.asarray(f0, dtype=np.float64)


def _harvest(x: np.ndarray, sr: int, *, fmin: float, fmax: float, hop_ms: float) -> np.ndarray:
    try:
        import pyworld
    except ImportError as exc:
        raise ImportError(
            "extract_f0(method='harvest') needs the optional package 'pyworld' "
            "(pip install pyworld); use method='yin' for the dependency-free tracker."
        ) from exc
    f0, _ = pyworld.harvest(
        np.ascontiguousarray(x, dtype=np.float64),
        sr,
        f0_floor=fmin,
        f0_ceil=fmax,
        frame_period=hop_ms,
    )
    return np.asarray(f0, dtype=np.float64)


def extract_f0(
    wav: np.ndarray,
    sr: int,
    *,
    method: str = "yin",
    fmin: float = 60.0,
    fmax: float = 600.0,
    hop_ms: float = 10.0,
    threshold: float = 0.15,
    silence_db: float = -50.0,
) -> np.ndarray:
    """Frame-wise F0 in Hz; **unvoiced frames are 0.0** (never NaN).

    Returns ``1 + len(wav) // hop`` frames with ``hop = round(sr * hop_ms / 1000)``; frame
    ``i`` is centred at ``i * hop / sr`` seconds.

    Methods:

    * ``"yin"`` (default): numpy-only YIN. ``threshold`` is the YIN aperiodicity threshold
      and frames below ``silence_db`` dBFS are forced unvoiced.
    * ``"harvest"``: WORLD Harvest via the optional ``pyworld`` package (imported lazily;
      a clear ImportError is raised when missing). The output is trimmed / zero-padded to
      the same frame count as YIN. ``threshold`` and ``silence_db`` are ignored.
    """
    if method not in F0_METHODS:
        raise ValueError(f"unknown F0 method {method!r}; choose from {F0_METHODS}")
    if not 0 < fmin < fmax:
        raise ValueError(f"need 0 < fmin < fmax, got fmin={fmin}, fmax={fmax}")
    if sr <= 0:
        raise ValueError(f"sample rate must be positive, got {sr}")
    x, _ = _clean(wav)
    hop = _hop_samples(sr, hop_ms)
    n_out = 1 + len(x) // hop
    if len(x) == 0:
        return np.zeros(n_out)
    if method == "yin":
        return _yin(
            x, sr, fmin=fmin, fmax=fmax, hop=hop, threshold=threshold, silence_db=silence_db
        )
    f0 = _harvest(x, sr, fmin=fmin, fmax=fmax, hop_ms=hop_ms)
    out = np.zeros(n_out)
    out[: min(n_out, len(f0))] = f0[:n_out]
    return out


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def dtw_path(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost monotone alignment path through a ``(n, m)`` local-cost matrix.

    Steps are (1, 0), (0, 1) and (1, 1) with equal weight; the path runs from (0, 0) to
    (n - 1, m - 1). The recursion is vectorised along anti-diagonals.
    """
    c = np.asarray(cost, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError(f"cost must be 2-D, got shape {c.shape}")
    n, m = c.shape
    if n == 0 or m == 0:
        return []
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for k in range(2, n + m + 1):
        ii = np.arange(max(1, k - m), min(n, k - 1) + 1)
        jj = k - ii
        prev = np.minimum(np.minimum(acc[ii - 1, jj - 1], acc[ii - 1, jj]), acc[ii, jj - 1])
        acc[ii, jj] = c[ii - 1, jj - 1] + prev

    path = [(n - 1, m - 1)]
    i, j = n, m
    while (i, j) != (1, 1):
        options = (acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])
        step = int(np.argmin(options))  # ties prefer the diagonal
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
        path.append((i - 1, j - 1))
    path.reverse()
    return path


def _mfcc(x: np.ndarray, hop: int, n_frames: int) -> np.ndarray:
    """(n_frames, 13) mean-normalised MFCCs at :data:`ANALYSIS_SR` for DTW."""
    import torch
    import torchaudio

    transform = torchaudio.transforms.MFCC(
        sample_rate=ANALYSIS_SR,
        n_mfcc=13,
        melkwargs={
            "n_fft": 512,
            "win_length": int(0.025 * ANALYSIS_SR),
            "hop_length": hop,
            "n_mels": 40,
            "center": True,
        },
    )
    with torch.no_grad():
        feats = transform(torch.from_numpy(x.astype(np.float32))).numpy().T.astype(np.float64)
    out = np.zeros((n_frames, feats.shape[1]))
    k = min(n_frames, len(feats))
    out[:k] = feats[:k]
    if k < n_frames and k > 0:
        out[k:] = feats[k - 1]
    return np.asarray(out - out.mean(axis=0, keepdims=True))


# ---------------------------------------------------------------------------
# F0 comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F0Metrics:
    """F0 agreement between a synthesised utterance and a reference recording.

    Undefined values (e.g. no frame voiced in both) are NaN on the object and ``None`` in
    :meth:`to_dict`.
    """

    f0_rmse_cent: float
    """RMSE of 1200*log2(gen/ref) over aligned frames voiced in both."""
    f0_rmse_cent_centered: float
    """Same after removing the mean cent offset (contour shape only, ignores pitch level)."""
    f0_rmse_hz: float
    log_f0_corr: float
    """Pearson correlation of log F0 over aligned frames voiced in both."""
    vuv_error: float
    """Fraction of aligned frame pairs whose voicing decision differs."""
    mean_f0_gen_hz: float
    """Mean F0 over all voiced frames of the generated audio (alignment independent)."""
    mean_f0_ref_hz: float
    mean_f0_diff_hz: float
    """mean_f0_gen_hz - mean_f0_ref_hz."""
    mean_f0_diff_cent: float
    """1200*log2(mean_f0_gen_hz / mean_f0_ref_hz)."""
    n_aligned: int
    n_both_voiced: int
    align: str

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in asdict(self).items():
            out[key] = None if isinstance(value, float) and math.isnan(value) else value
        return out


def _prepare(wav: np.ndarray, sr: int) -> np.ndarray:
    x, _ = _clean(wav)
    return np.asarray(resample(x.astype(np.float32), sr, ANALYSIS_SR), dtype=np.float64)


def _alignment(
    gen: np.ndarray, ref: np.ndarray, n_gen: int, n_ref: int, hop: int, align: str
) -> tuple[np.ndarray, np.ndarray]:
    if align == "none":
        idx_ref = np.arange(n_ref)
        idx_gen = np.rint(np.linspace(0, n_gen - 1, n_ref)).astype(int)
        return idx_gen, idx_ref
    a = _mfcc(gen, hop, n_gen).astype(np.float64)
    b = _mfcc(ref, hop, n_ref).astype(np.float64)
    # Euclidean distance matrix in numpy (scipy is not a core dependency; CI has none).
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    cost = np.sqrt(np.maximum(sq, 0.0))
    path = np.asarray(dtw_path(cost), dtype=int)
    return path[:, 0], path[:, 1]


def _nan_if_empty(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) else math.nan


def f0_metrics(
    gen_wav: np.ndarray,
    gen_sr: int,
    ref_wav: np.ndarray,
    ref_sr: int,
    *,
    align: str = "dtw",
    method: str = "yin",
    fmin: float = 60.0,
    fmax: float = 600.0,
    hop_ms: float = 10.0,
) -> F0Metrics:
    """Compare F0 of synthesised speech with a recording of the same sentence.

    Both signals are resampled to 16 kHz and F0 is extracted with :func:`extract_f0`.
    Frames are then paired:

    * ``align="dtw"``: DTW over 13-dim MFCCs (torchaudio, 25 ms window, same hop as F0,
      per-utterance mean normalisation, Euclidean cost); every pair on the path is used.
    * ``align="none"``: each reference frame is paired with the generated frame at the same
      relative position (linear time stretch).

    RMSE (cent / Hz) and log-F0 Pearson correlation use pairs voiced in both; V/UV error
    uses all pairs; mean F0 uses all voiced frames of each signal independently.
    """
    if align not in ALIGN_METHODS:
        raise ValueError(f"unknown align {align!r}; choose from {ALIGN_METHODS}")
    gen = _prepare(gen_wav, gen_sr)
    ref = _prepare(ref_wav, ref_sr)
    hop = _hop_samples(ANALYSIS_SR, hop_ms)
    f0_gen = extract_f0(gen, ANALYSIS_SR, method=method, fmin=fmin, fmax=fmax, hop_ms=hop_ms)
    f0_ref = extract_f0(ref, ANALYSIS_SR, method=method, fmin=fmin, fmax=fmax, hop_ms=hop_ms)

    idx_gen, idx_ref = _alignment(gen, ref, len(f0_gen), len(f0_ref), hop, align)
    g_all = f0_gen[idx_gen]
    r_all = f0_ref[idx_ref]
    v_gen = g_all > 0
    v_ref = r_all > 0
    both = v_gen & v_ref
    g = g_all[both]
    r = r_all[both]

    if len(g):
        cents = 1200.0 * np.log2(g / r)
        rmse_cent = float(np.sqrt(np.mean(cents**2)))
        rmse_cent_centered = float(np.std(cents))
        rmse_hz = float(np.sqrt(np.mean((g - r) ** 2)))
    else:
        rmse_cent = rmse_cent_centered = rmse_hz = math.nan
    corr = math.nan
    if len(g) >= 2:
        lg, lr = np.log(g), np.log(r)
        if np.std(lg) > 1e-12 and np.std(lr) > 1e-12:
            corr = float(np.corrcoef(lg, lr)[0, 1])

    mean_gen = _nan_if_empty(f0_gen[f0_gen > 0])
    mean_ref = _nan_if_empty(f0_ref[f0_ref > 0])
    both_means = not (math.isnan(mean_gen) or math.isnan(mean_ref))
    return F0Metrics(
        f0_rmse_cent=rmse_cent,
        f0_rmse_cent_centered=rmse_cent_centered,
        f0_rmse_hz=rmse_hz,
        log_f0_corr=corr,
        vuv_error=float(np.mean(v_gen != v_ref)) if len(v_gen) else math.nan,
        mean_f0_gen_hz=mean_gen,
        mean_f0_ref_hz=mean_ref,
        mean_f0_diff_hz=mean_gen - mean_ref if both_means else math.nan,
        mean_f0_diff_cent=1200.0 * math.log2(mean_gen / mean_ref) if both_means else math.nan,
        n_aligned=len(idx_gen),
        n_both_voiced=int(both.sum()),
        align=align,
    )


# ---------------------------------------------------------------------------
# Duration / rate
# ---------------------------------------------------------------------------


def duration_ratio(gen_s: float, ref_s: float) -> float:
    """``gen_s / ref_s``; NaN when ``ref_s`` is 0. Negative durations raise ValueError."""
    if gen_s < 0 or ref_s < 0:
        raise ValueError(f"durations must be non-negative, got gen={gen_s}, ref={ref_s}")
    return gen_s / ref_s if ref_s > 0 else math.nan


def speech_rate(n_units: int | float, speech_s: float) -> float:
    """Units (e.g. morae, supplied by the caller) per second of speech; NaN if ``speech_s`` is 0."""
    if n_units < 0 or speech_s < 0:
        raise ValueError(f"need non-negative inputs, got n_units={n_units}, speech_s={speech_s}")
    return float(n_units) / speech_s if speech_s > 0 else math.nan


__all__ = [
    "F0Metrics",
    "SignalStats",
    "analyze_signal",
    "duration_ratio",
    "dtw_path",
    "extract_f0",
    "f0_metrics",
    "speech_rate",
]
