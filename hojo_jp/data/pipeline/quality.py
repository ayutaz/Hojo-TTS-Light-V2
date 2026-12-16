"""Quality stage of the preprocessing pipeline.

Measures each utterance and rejects the ones that are unusable for TTS training:

* ``clipping``                 -- absolute saturation (|x| >= 0.999) and amplitude-independent
                                  flat-top plateaus (survive loudness normalisation).
* ``low_snr``                  -- WADA-SNR (Kim & Stern 2008) and a frame-energy percentile SNR.
* ``low_dnsmos``               -- DNSMOS P.835 SIG / BAK / OVRL (Microsoft DNS-Challenge ONNX).
* ``bgm_suspected``            -- loud low-energy frames whose spectral peaks stay at fixed
                                  frequencies (a held music bed).
* ``sfx_suspected``            -- isolated short transients (clicks, hits) between speech.
* ``multi_speaker_suspected``  -- bimodal F0 over 0.5 s block medians, and/or a low
                                  cosine similarity between 2 s speaker embeddings (optional).

Every metric is written to ``item.metrics["quality.<name>"]`` whether or not a threshold is
set; a threshold of ``None`` means "measure but never reject".

Rejection policy: all checks run, every failed rule is collected. ``Decision.reason`` is the
reason of the *first* failure in the fixed order above (clipping, low_snr, low_dnsmos,
bgm_suspected, sfx_suspected, multi_speaker_suspected); ``detail["reasons"]`` lists every
distinct reason in that order and ``detail["failures"]`` holds one dict per failed rule:
``{"reason", "metric", "value", "threshold", "rule"}`` where ``rule`` says what a passing
value must satisfy: ``"min"`` (value >= threshold), ``"max"`` (value <= threshold) or
``"max_exclusive"`` (value < threshold; used by the composite BGM / SFX / F0 rules, whose
other conditions are listed alongside). Empty, all-zero or non-finite audio is rejected up
front with ``"empty_audio"`` / ``"non_finite_audio"``. ``QualityConfig(enabled=False)``
makes ``process`` a no-op (no decisions, no metrics).

Hand-off with earlier stages: clipping is judged on flat tops, which survive gain changes,
so ``audio.peak_before_norm`` from the loudness stage is not needed (and not read).

Input may be at any sample rate. Clipping and WADA-SNR use the waveform at its own rate;
everything else uses a 16 kHz copy (torchaudio sinc resampling), which is also what
DNSMOS needs.
"""

from __future__ import annotations

import hashlib
import math
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torchaudio.functional as taf

from hojo_jp.data.pipeline.dnsmos_torch import DnsmosTorch
from hojo_jp.data.pipeline.runtime import cpu_threads, resolve_device
from hojo_jp.data.pipeline.types import Item

__all__ = [
    "DNSMOS_BACKENDS",
    "DNSMOS_INPUT_LENGTH",
    "DNSMOS_SAMPLE_RATE",
    "DNSMOS_SHA256",
    "DNSMOS_URL",
    "BgmFeatures",
    "ClippingStats",
    "DnsmosP835",
    "DnsmosResult",
    "F0Stats",
    "OnnxSessionLike",
    "QualityConfig",
    "QualityStage",
    "bgm_features",
    "clipping_stats",
    "ensure_dnsmos_model",
    "estimate_f0",
    "f0_bimodality",
    "select_dnsmos_backend",
    "select_ort_providers",
    "simple_snr_db",
    "wada_snr_db",
]

ANALYSIS_SR = 16_000
_EPS = 1e-12

# ---------------------------------------------------------------------------
# DNSMOS P.835
# ---------------------------------------------------------------------------
# Source (procedure and coefficients reproduced from):
#   https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/dnsmos_local.py
#   (last change 6412bc5834c9f18af841c21eb5c5717599258dcc, 2023-01-10)
# Procedure of ComputeScore.__call__ for the primary model (P.808 model_v8.onnx not used):
#   1. resample to 16 kHz;
#   2. while len(audio) < int(9.01 * 16000): audio = np.append(audio, audio)
#      (short clips are *doubled* repeatedly, not zero-padded);
#   3. num_hops = int(np.floor(len(audio) / fs) - 9.01) + 1, hop = 1 s;
#      segment idx = audio[int(idx * fs) : int((idx + 9.01) * fs)], shorter segments skipped;
#   4. raw (SIG, BAK, OVRL) = sig_bak_ovr.onnx(float32 [1, 144160]) per segment;
#   5. calibrated = np.poly1d(coeffs)(raw) per segment (is_personalized_MOS=False):
#        p_ovr = [-0.06766283, 1.11546468, 0.04602535]
#        p_sig = [-0.08397278, 1.22083953, 0.0052439]
#        p_bak = [-0.13166888, 1.60915514, -0.39604546]
#   6. clip score = mean over segments (of raw and of calibrated values separately).
# Quirk kept on purpose: int((idx + 9.01) * 16000) is 1 sample short for idx = 7..23 (float
# rounding), so those segments fail the length test and are skipped by the official code;
# clips up to ~33 s are scored on the windows starting at 0..6 s only. ``num_segments``
# reports how many windows were actually scored.
# Differences: windows of many clips are scored together in batches of ``batch_size`` (the
# model has a dynamic batch axis), the model may run as a torch port on the GPU
# (``dnsmos_torch``, same weights), and we resample with torchaudio instead of librosa.
DNSMOS_SAMPLE_RATE = 16_000
DNSMOS_INPUT_LENGTH = 9.01
DNSMOS_URL = (
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/"
    "82f1b17e7776a43eee395d0f45bae8abb700ad00/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
)
DNSMOS_SHA256 = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"  # 1,157,965 B
DNSMOS_FILENAME = "sig_bak_ovr.onnx"
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])


class OnnxSessionLike(Protocol):
    """The part of ``onnxruntime.InferenceSession`` used here (fakes implement this)."""

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> Sequence[Any]: ...


@dataclass(frozen=True)
class DnsmosResult:
    sig: float
    bak: float
    ovrl: float
    sig_raw: float
    bak_raw: float
    ovrl_raw: float
    num_hops: int  # as computed by the official script
    num_segments: int  # windows actually scored (see the rounding quirk above)


def _available_ort_providers() -> list[str]:
    import onnxruntime as ort

    return list(ort.get_available_providers())


def select_ort_providers(device: str = "auto") -> list[str]:
    """onnxruntime providers for ``device`` in {"auto", "cpu", "cuda"}.

    "auto" uses CUDA when the installed onnxruntime has it, else CPU. CoreML is never chosen
    (it recompiles per input shape and gave no gain for this small model).
    """
    cpu, cuda = "CPUExecutionProvider", "CUDAExecutionProvider"
    if device == "cpu":
        return [cpu]
    available = _available_ort_providers()
    if device == "cuda":
        if cuda not in available:
            raise RuntimeError(f"CUDAExecutionProvider not available (have {available})")
        return [cuda, cpu]
    if device != "auto":
        raise ValueError(f"unknown device {device!r}")
    return [cuda, cpu] if cuda in available else [cpu]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as resp, dest.open("wb") as out:  # noqa: S310
        while chunk := resp.read(1 << 20):
            out.write(chunk)


def ensure_dnsmos_model(
    model_dir: str | Path = "~/.cache/hojo_jp/models",
    *,
    url: str = DNSMOS_URL,
    sha256: str | None = DNSMOS_SHA256,
) -> Path:
    """Return ``<model_dir>/dnsmos/sig_bak_ovr.onnx``, downloading it (1.2 MB) if missing.

    The file is checked against ``sha256`` (pass ``None`` to skip). An existing file with a
    wrong hash raises ``ValueError`` and is left in place.
    """
    target = Path(model_dir).expanduser() / "dnsmos" / DNSMOS_FILENAME
    if target.is_file():
        if sha256 is not None and (got := _sha256(target)) != sha256:
            raise ValueError(f"{target}: sha256 {got} != expected {sha256}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        _download_file(url, part)
        if sha256 is not None and (got := _sha256(part)) != sha256:
            raise ValueError(f"downloaded {url}: sha256 {got} != expected {sha256}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return np.asarray(x, dtype=np.float32)
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    return taf.resample(t, orig_freq=int(sr), new_freq=int(target)).numpy()


DNSMOS_BACKENDS = ("auto", "onnxruntime", "torch")


def select_dnsmos_backend(backend: str = "auto", device: str = "auto") -> str:
    """``"onnxruntime"`` or ``"torch"`` for the configured backend and device.

    ``auto`` picks torch when ``device`` resolves to CUDA (only the CPU build of onnxruntime
    can be installed next to the core dependencies), else onnxruntime, so CPU-only machines
    keep the original behaviour.
    """
    if backend not in DNSMOS_BACKENDS:
        raise ValueError(f"unknown DNSMOS backend {backend!r}; expected one of {DNSMOS_BACKENDS}")
    if backend != "auto":
        return backend
    return "torch" if resolve_device(device).type == "cuda" else "onnxruntime"


def _ort_session(path: Path, device: str, num_threads: int) -> OnnxSessionLike:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # 0 -> the thread count chosen by runtime.configure_threads (cgroup-aware); if that has
    # not run either, onnxruntime's default (which counts the host's cores, not the quota).
    n = num_threads if num_threads > 0 else cpu_threads(0)
    if n > 0:
        opts.intra_op_num_threads = n
    sess: OnnxSessionLike = ort.InferenceSession(
        str(path), sess_options=opts, providers=select_ort_providers(device)
    )
    return sess


def _dnsmos_windows(audio: np.ndarray) -> tuple[list[np.ndarray], int]:
    """Windows actually scored and ``num_hops``, exactly as ``dnsmos_local.py`` cuts them."""
    fs = DNSMOS_SAMPLE_RATE
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise ValueError("DNSMOS needs a non-empty waveform")
    len_samples = int(DNSMOS_INPUT_LENGTH * fs)
    while len(audio) < len_samples:
        audio = np.append(audio, audio)
    num_hops = int(np.floor(len(audio) / fs) - DNSMOS_INPUT_LENGTH) + 1
    hop_len_samples = fs
    segs = []
    for idx in range(num_hops):
        seg = audio[int(idx * hop_len_samples) : int((idx + DNSMOS_INPUT_LENGTH) * hop_len_samples)]
        if len(seg) < len_samples:
            continue
        segs.append(seg)
    return segs, num_hops


class DnsmosP835:
    """DNSMOS P.835 (SIG/BAK/OVRL) on raw 16 kHz waveforms, as in ``dnsmos_local.py``.

    ``session`` is an onnxruntime session (or a fake with the same ``run``) or a
    :class:`~hojo_jp.data.pipeline.dnsmos_torch.DnsmosTorch`. Windows of several clips are
    scored together, ``batch_size`` windows per model call.
    """

    def __init__(self, session: OnnxSessionLike | DnsmosTorch, *, batch_size: int = 16) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.session = session
        self.batch_size = int(batch_size)

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        device: str = "auto",
        num_threads: int = 0,
        backend: str = "auto",
        batch_size: int = 16,
        allow_tf32: bool = False,
    ) -> DnsmosP835:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(
                f"DNSMOS model not found: {p}. Download it with "
                "hojo_jp.data.pipeline.quality.ensure_dnsmos_model(model_dir) "
                "or set dnsmos_auto_download: true."
            )
        if select_dnsmos_backend(backend, device) == "torch":
            # torch's CPU threads are process-wide (runtime.configure_threads).
            model = DnsmosTorch.from_onnx(p, resolve_device(device), allow_tf32=allow_tf32)
            return cls(model, batch_size=batch_size)
        return cls(_ort_session(p, device, num_threads), batch_size=batch_size)

    def _raw(self, batch: np.ndarray) -> np.ndarray:
        if isinstance(self.session, DnsmosTorch):
            out = self.session.run(batch)
        else:
            out = self.session.run(None, {"input_1": batch})[0]
        return np.asarray(out, dtype=np.float64).reshape(batch.shape[0], 3)

    def score(self, audio: np.ndarray, sample_rate: int) -> DnsmosResult:
        return self.score_16k(
            _resample(np.asarray(audio).reshape(-1), sample_rate, DNSMOS_SAMPLE_RATE)
        )

    def score_16k(self, audio: np.ndarray) -> DnsmosResult:
        return self.score_16k_batch([audio])[0]

    def score_16k_batch(self, audios: Sequence[np.ndarray]) -> list[DnsmosResult]:
        """:meth:`score_16k` of every clip; their windows share model calls."""
        cut = [_dnsmos_windows(a) for a in audios]
        segs = [s for segs, _ in cut for s in segs]
        raws = []
        for i in range(0, len(segs), self.batch_size):
            raws.append(self._raw(np.stack(segs[i : i + self.batch_size]).astype(np.float32)))
        raw_all = np.concatenate(raws) if raws else np.zeros((0, 3))
        results = []
        start = 0
        for clip_segs, num_hops in cut:
            raw = raw_all[start : start + len(clip_segs)]
            start += len(clip_segs)
            sig_raw, bak_raw, ovr_raw = raw[:, 0], raw[:, 1], raw[:, 2]
            results.append(
                DnsmosResult(
                    sig=float(np.mean(_P_SIG(sig_raw))),
                    bak=float(np.mean(_P_BAK(bak_raw))),
                    ovrl=float(np.mean(_P_OVR(ovr_raw))),
                    sig_raw=float(np.mean(sig_raw)),
                    bak_raw=float(np.mean(bak_raw)),
                    ovrl_raw=float(np.mean(ovr_raw)),
                    num_hops=num_hops,
                    num_segments=len(clip_segs),
                )
            )
        return results


# ---------------------------------------------------------------------------
# Clipping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClippingStats:
    abs_ratio: float  # fraction of samples with |x| >= abs_threshold
    plateau_ratio: float  # fraction of samples inside flat-top plateaus
    plateau_runs: int  # number of plateaus
    plateau_longest: int  # longest plateau in samples


def clipping_stats(
    x: np.ndarray,
    *,
    abs_threshold: float = 0.999,
    plateau_rel: float = 0.99,
    flat_tol: float = 1e-5,
    min_run: int = 3,
) -> ClippingStats:
    """Absolute saturation plus amplitude-independent flat-top detection.

    A plateau is a run of >= ``min_run`` consecutive samples that are all >= ``plateau_rel``
    of the positive peak (or <= ``plateau_rel`` of the negative peak; each polarity has its
    own peak so one-sided clipping is found) and whose neighbours differ by <=
    ``flat_tol * max|x|``. A gain change (loudness normalisation) keeps such runs flat, so
    clipping that happened before normalisation is still visible. Smooth signals cannot
    stay within 1e-5 of their peak for 3 samples unless their frequency is below about
    ``sr * 7e-4`` (17 Hz at 24 kHz).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size
    if n == 0:
        return ClippingStats(0.0, 0.0, 0, 0)
    abs_ratio = float(np.mean(np.abs(x) >= abs_threshold))
    scale = float(np.max(np.abs(x)))
    if scale <= 0.0 or n < 2:
        return ClippingStats(abs_ratio, 0.0, 0, 0)
    hi = np.zeros(n, dtype=bool)
    pos, neg = float(np.max(x)), float(np.min(x))
    if pos > 0.0:
        hi |= x >= plateau_rel * pos
    if neg < 0.0:
        hi |= x <= plateau_rel * neg
    flat = hi[:-1] & hi[1:] & (np.abs(np.diff(x)) <= flat_tol * scale)
    edges = np.diff(np.concatenate([[0], flat.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    lengths = (ends - starts) + 1  # k flat pairs cover k + 1 samples
    lengths = lengths[lengths >= min_run]
    return ClippingStats(
        abs_ratio=abs_ratio,
        plateau_ratio=float(lengths.sum()) / n,
        plateau_runs=int(lengths.size),
        plateau_longest=int(lengths.max()) if lengths.size else 0,
    )


# ---------------------------------------------------------------------------
# SNR
# ---------------------------------------------------------------------------
# WADA-SNR: C. Kim and R. M. Stern, "Robust signal-to-noise ratio estimation based on
# waveform amplitude distribution analysis", Interspeech 2008.
# http://www.cs.cmu.edu/~robust/Papers/KimSternIS08.pdf
# Speech amplitude ~ Gamma(shape 0.4), noise ~ Gaussian; G(SNR) = log E|z| - E log|z| of
# the mixture is tabulated for SNR = -20..100 dB. Table from the Python port
#   https://gist.github.com/johnmeade/d8d2c67b87cda95cd253f55c21387e75
# of the MATLAB reference https://labrosa.ee.columbia.edu/projects/snreval/ .
# Sanity: G(-20 dB) ~ Gaussian value log(sqrt(2/pi)) + (euler_gamma + log 2) / 2 = 0.4094 and
# G(100 dB) ~ Gamma value log(0.4) - digamma(0.4) = 1.645 (tested).
WADA_DB = np.arange(-20, 101, dtype=np.float64)
WADA_G_TABLE = np.array([
    0.40974774, 0.40986926, 0.40998566, 0.40969089, 0.40986186, 0.40999006, 0.41027138,
    0.41052627, 0.41101024, 0.41143264, 0.41231718, 0.41337272, 0.41526426, 0.4178192,
    0.42077252, 0.42452799, 0.42918886, 0.43510373, 0.44234195, 0.45161485, 0.46221153,
    0.47491647, 0.48883809, 0.50509236, 0.52353709, 0.54372088, 0.56532427, 0.58847532,
    0.61346212, 0.63954496, 0.66750818, 0.69583724, 0.72454762, 0.75414799, 0.78323148,
    0.81240985, 0.84219775, 0.87166406, 0.90030504, 0.92880418, 0.95655449, 0.9835349,
    1.01047155, 1.0362095, 1.06136425, 1.08579312, 1.1094819, 1.13277995, 1.15472826,
    1.17627308, 1.19703503, 1.21671694, 1.23535898, 1.25364313, 1.27103891, 1.28718029,
    1.30302865, 1.31839527, 1.33294817, 1.34700935, 1.3605727, 1.37345513, 1.38577122,
    1.39733504, 1.40856397, 1.41959619, 1.42983624, 1.43958467, 1.44902176, 1.45804831,
    1.46669568, 1.47486938, 1.48269965, 1.49034339, 1.49748214, 1.50435106, 1.51076426,
    1.51698915, 1.5229097, 1.528578, 1.53389835, 1.5391211, 1.5439065, 1.54858517,
    1.55310776, 1.55744391, 1.56164927, 1.56566348, 1.56938671, 1.57307767, 1.57654764,
    1.57980083, 1.58304129, 1.58602496, 1.58880681, 1.59162477, 1.5941969, 1.59693155,
    1.599446, 1.60185011, 1.60408668, 1.60627134, 1.60826199, 1.61004547, 1.61192472,
    1.61369656, 1.61534074, 1.61688905, 1.61838916, 1.61985374, 1.62135878, 1.62268119,
    1.62390423, 1.62513143, 1.62632463, 1.6274027, 1.62842767, 1.62945532, 1.6303307,
    1.63128026, 1.63204102,
])  # fmt: skip


def wada_snr_db(x: np.ndarray) -> float | None:
    """WADA-SNR in dB (clamped to [-20, 100]); ``None`` for empty or all-zero input.

    Mirrors the reference port: peak-normalise, floor |x| at 1e-10, G = log(mean|x|) -
    mean(log|x|), take the last table entry below G and interpolate linearly. (Its final
    energy split returns the interpolated value unchanged, so it is omitted.)
    """
    eps = 1e-10
    a = np.abs(np.asarray(x, dtype=np.float64).reshape(-1))
    if a.size == 0 or not np.any(a > 0.0):
        return None
    a = np.maximum(a / a.max(), eps)
    g = math.log(max(eps, float(a.mean()))) - float(np.log(a).mean())
    below = np.flatnonzero(WADA_G_TABLE < g)
    if below.size == 0:
        return float(WADA_DB[0])
    i = int(below.max())
    if i == WADA_DB.size - 1:
        return float(WADA_DB[-1])
    g0, g1 = WADA_G_TABLE[i], WADA_G_TABLE[i + 1]
    return float(WADA_DB[i] + (g - g0) / (g1 - g0) * (WADA_DB[i + 1] - WADA_DB[i]))


def _frames(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if x.size < frame:
        return np.zeros((0, frame), dtype=x.dtype)
    return np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]


def simple_snr_db(
    x: np.ndarray,
    sample_rate: int,
    *,
    low_pct: float = 10.0,
    high_pct: float = 95.0,
    frame_s: float = 0.025,
    hop_s: float = 0.010,
) -> float | None:
    """Percentile SNR: frame energies E, noise = P_low(E), signal = P_high(E) - noise.

    Clamped to [-20, 100] dB. After silence trimming the low percentile often falls on quiet
    speech rather than pauses, so this under-estimates the SNR of clean but pause-free clips.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    frame = max(1, int(round(frame_s * sample_rate)))
    hop = max(1, int(round(hop_s * sample_rate)))
    fr = _frames(x, frame, hop)
    if fr.shape[0] == 0:
        return None
    e = np.mean(fr**2, axis=1)
    lo, hi = float(np.percentile(e, low_pct)), float(np.percentile(e, high_pct))
    if hi <= 0.0:
        return None
    if lo <= _EPS * hi:
        return 100.0
    return float(np.clip(10.0 * math.log10(max(hi - lo, _EPS * hi) / lo), -20.0, 100.0))


# ---------------------------------------------------------------------------
# BGM / sound effects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BgmFeatures:
    valley_rel_db: float  # median level of the quietest frames minus the P95 level (dB)
    valley_tonality_db: float  # peak prominence of their time-averaged spectrum (dB)
    valley_persistence: float  # share of valley frames with a peak at the same bins (0..1)
    transient_count: int  # isolated short energy spikes
    transient_rate: float  # spikes per second


def _running_median(v: np.ndarray, width: int) -> np.ndarray:
    half = width // 2
    padded = np.pad(v, half, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=-1)


def bgm_features(
    a16: np.ndarray,
    *,
    valley_pct: float = 20.0,
    transient_rise_db: float = 20.0,
) -> BgmFeatures | None:
    """Features for the BGM / sound-effect heuristics on a 16 kHz waveform.

    * Valley frames = the ``valley_pct`` % quietest 64 ms frames (hop 10 ms). In clean,
      trimmed speech they are pauses or quiet consonants, far below the speech level.
      A music bed keeps them loud (``valley_rel_db`` high).
    * Tonality (reported only): average the valley frames' power spectra, take 10*log10,
      subtract a 500 Hz running median (spectral envelope), and average the 5 largest
      excesses in 80-4000 Hz. High for music but also for speech harmonics.
    * Persistence (used by the rule): in each valley frame mark the bins that are a local
      maximum >= 6 dB above that frame's 500 Hz running median (+-1 bin tolerance); for each
      bin in 80-4000 Hz take the share of valley frames in which it is marked, and average
      the 5 largest shares. A held chord scores ~1 (same bins in every frame); speech scores
      ~0.6-0.7 because F0 moves between syllables; noise ~0.3.
    * Transients: 10 ms frames (hop 5 ms); a frame is a spike if it is the maximum within
      +-30 ms, it is >= ``transient_rise_db`` above both frames 30 ms away, and it is within
      40 dB of the P95 level. Plosives are usually followed by a vowel and are not isolated.
    """
    x = np.asarray(a16, dtype=np.float64).reshape(-1)
    n_fft, hop = 1024, 160
    fr = _frames(x, n_fft, hop)
    if fr.shape[0] < 10:
        return None
    lvl = 10.0 * np.log10(np.mean(fr**2, axis=1) + _EPS)
    ref = float(np.percentile(lvl, 95))
    valley = lvl <= np.percentile(lvl, valley_pct)
    valley_rel = float(np.median(lvl[valley]) - ref)
    pv = np.abs(np.fft.rfft(fr[valley] * np.hanning(n_fft), axis=1)) ** 2
    spec = pv.mean(axis=0)
    log_spec = 10.0 * np.log10(spec + _EPS * float(spec.max() + _EPS))
    bin_hz = ANALYSIS_SR / n_fft
    env = _running_median(log_spec, int(round(500.0 / bin_hz)) | 1)
    band = slice(int(80 / bin_hz), int(4000 / bin_hz) + 1)
    prom = (log_spec - env)[band]
    tonality = float(np.mean(np.sort(prom)[-5:]))
    width = int(round(500.0 / bin_hz)) | 1
    lv = 10.0 * np.log10(pv + _EPS * float(pv.max() + _EPS))
    padded = np.pad(lv, ((0, 0), (width // 2, width // 2)), mode="edge")
    envs = np.median(np.lib.stride_tricks.sliding_window_view(padded, width, axis=1), axis=-1)
    left = np.pad(lv, ((0, 0), (1, 0)), mode="edge")[:, :-1]
    right = np.pad(lv, ((0, 0), (0, 1)), mode="edge")[:, 1:]
    peak = (lv - envs >= 6.0) & (lv >= left) & (lv >= right)
    peak[:, 1:] |= peak[:, :-1].copy()
    peak[:, :-1] |= peak[:, 1:].copy()
    persistence = float(np.mean(np.sort(peak.mean(axis=0)[band])[-5:]))

    sfr = _frames(x, 160, 80)
    d = 10.0 * np.log10(np.mean(sfr**2, axis=1) + _EPS)
    k = 6  # 30 ms at hop 5 ms
    count = 0
    if d.size > 2 * k:
        sref = float(np.percentile(d, 95))
        local_max = np.lib.stride_tricks.sliding_window_view(np.pad(d, k, mode="edge"), 2 * k + 1)
        is_max = d >= local_max.max(axis=1)
        before = np.pad(d, (k, 0), mode="edge")[: d.size]
        after = np.pad(d, (0, k), mode="edge")[k:]
        spike = is_max & (d - np.maximum(before, after) >= transient_rise_db) & (d >= sref - 40.0)
        idx = np.flatnonzero(spike)
        if idx.size:
            count = 1 + int(np.sum(np.diff(idx) > k))  # merge plateaus of equal maxima
    dur = x.size / ANALYSIS_SR
    return BgmFeatures(valley_rel, tonality, persistence, count, count / dur if dur > 0 else 0.0)


# ---------------------------------------------------------------------------
# F0 / multiple speakers
# ---------------------------------------------------------------------------


def estimate_f0(
    x: np.ndarray,
    sample_rate: int,
    *,
    f0_min: float = 60.0,
    f0_max: float = 500.0,
    voicing_threshold: float = 0.7,
    level_floor_db: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Frame-wise F0 (Hz, 0 when unvoiced) and voiced mask; 40 ms frames, 10 ms hop at 16 kHz.

    Normalised cross-correlation r(l) / sqrt(E[0:N-l] * E[l:N]) per frame (FFT). The chosen
    lag is the *smallest* local maximum reaching 90 % of the best NCCF in [fs/f0_max,
    fs/f0_min] (guards against octave-down errors), refined by parabolic interpolation. A
    frame is voiced when that NCCF >= ``voicing_threshold`` and its level is within
    ``level_floor_db`` of the P95 frame level.
    """
    a = _resample(np.asarray(x).reshape(-1), sample_rate, ANALYSIS_SR).astype(np.float64)
    fs = ANALYSIS_SR
    lag_min = max(2, int(math.floor(fs / f0_max)))
    lag_max = int(math.ceil(fs / f0_min))
    n = max(640, 2 * lag_max + 2)
    fr = _frames(a, n, 160)
    if fr.shape[0] == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)
    fr = fr - fr.mean(axis=1, keepdims=True)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    spec = np.fft.rfft(fr, nfft, axis=1)
    r = np.fft.irfft(np.abs(spec) ** 2, nfft, axis=1)[:, : lag_max + 2]
    cs = np.concatenate([np.zeros((fr.shape[0], 1)), np.cumsum(fr**2, axis=1)], axis=1)
    lags = np.arange(lag_max + 2)
    e0 = cs[:, n - lags]
    el = cs[:, [n]] - cs[:, lags]
    nccf = r / np.sqrt(e0 * el + _EPS)
    seg = nccf[:, lag_min - 1 : lag_max + 2]  # one neighbour on each side
    core = seg[:, 1:-1]
    best = core.max(axis=1)
    is_peak = (core >= seg[:, :-2]) & (core >= seg[:, 2:]) & (core >= 0.9 * best[:, None])
    is_peak &= best[:, None] > 0
    first = np.argmax(is_peak, axis=1)
    rows = np.arange(core.shape[0])
    has_peak = is_peak[rows, first]
    y0, y1, y2 = seg[rows, first], seg[rows, first + 1], seg[rows, first + 2]
    denom = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(np.abs(denom) > 1e-12, 0.5 * (y0 - y2) / denom, 0.0)
    lag = (first + lag_min) + np.clip(delta, -0.5, 0.5)
    level = 10.0 * np.log10(np.mean(fr**2, axis=1) + _EPS)
    voiced = (
        has_peak
        & (core[rows, first] >= voicing_threshold)
        & (level >= np.percentile(level, 95) - level_floor_db)
    )
    f0 = np.where(voiced, fs / lag, 0.0)
    return f0, voiced


@dataclass(frozen=True)
class F0Stats:
    voiced_ratio: float  # voiced frames / all frames
    median_hz: float  # median F0 of the voiced frames
    num_blocks: int  # blocks with enough voiced frames (the units clustered below)
    gap_semitones: float  # distance of the two Otsu cluster means in semitones
    minor_weight: float  # share of blocks in the smaller cluster
    separation: float  # Otsu between-class / total variance (uniform spread = 0.75)
    switch_rate: float  # cluster changes between consecutive blocks / (n - 1)


def f0_bimodality(
    f0: np.ndarray,
    voiced: np.ndarray,
    *,
    block_frames: int = 50,
    min_block_voiced: int = 10,
) -> F0Stats | None:
    """Two-cluster (Otsu) split of log-F0 medians over blocks of ``block_frames`` frames.

    Each block (0.5 s at the default 10 ms hop) with >= ``min_block_voiced`` voiced frames
    contributes the median of its voiced F0 in semitones; Otsu's threshold splits these
    block values. Medians average out within-speaker intonation and octave errors: on a
    male -> female demo clip the frame-level separation was 0.77 (barely above the 0.75 of
    a uniform spread) while block medians separate cleanly. ``block_frames=1`` gives the
    frame-level statistics. ``None`` when fewer than 2 blocks qualify.
    """
    f0 = np.asarray(f0, dtype=np.float64)
    voiced = np.asarray(voiced, dtype=bool)
    if f0.size == 0 or not np.any(voiced):
        return None
    vals: list[float] = []
    for b in range(0, f0.size, block_frames):
        fv = f0[b : b + block_frames][voiced[b : b + block_frames]]
        if fv.size >= min(min_block_voiced, block_frames):
            vals.append(float(np.median(12.0 * np.log2(fv / 55.0))))
    ratio = float(np.count_nonzero(voiced)) / float(f0.size)
    median_hz = float(np.median(f0[voiced]))
    st = np.asarray(vals)
    nb = st.size
    if nb < 2:
        return None
    s = np.sort(st)
    total_var = float(np.var(s))
    if total_var <= 1e-12:
        return F0Stats(ratio, median_hz, nb, 0.0, 0.0, 0.0, 0.0)
    c = np.cumsum(s)
    k = np.arange(1, nb)
    w0 = k / nb
    mu0 = c[:-1] / k
    mu1 = (c[-1] - c[:-1]) / (nb - k)
    between = w0 * (1 - w0) * (mu1 - mu0) ** 2
    i = int(np.argmax(between))
    labels = st > 0.5 * (s[i] + s[i + 1])
    switches = int(np.count_nonzero(labels[1:] != labels[:-1]))
    return F0Stats(
        voiced_ratio=ratio,
        median_hz=median_hz,
        num_blocks=nb,
        gap_semitones=float(mu1[i] - mu0[i]),
        minor_weight=float(min(w0[i], 1 - w0[i])),
        separation=float(between[i] / total_var),
        switch_rate=switches / (nb - 1),
    )


def _min_window_cosine(
    a16: np.ndarray, embed_fn: Callable[[np.ndarray], np.ndarray], window_s: float
) -> float | None:
    w = int(round(window_s * ANALYSIS_SR))
    n = a16.size // w if w > 0 else 0
    if n < 2:
        return None
    embs = np.stack(
        [np.asarray(embed_fn(a16[i * w : (i + 1) * w]), np.float64).reshape(-1) for i in range(n)]
    )
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + _EPS)
    return float(np.min(embs @ embs.T))


# ---------------------------------------------------------------------------
# Config and stage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds of the quality stage. A threshold of ``None`` measures without rejecting."""

    enabled: bool = True
    model_dir: str = "~/.cache/hojo_jp/models"

    # DNSMOS P.835. OVRL >= 3.0 is the cut used by the Emilia pipeline (He et al. 2024).
    dnsmos_enabled: bool = True
    dnsmos_model_path: str | None = None  # default <model_dir>/dnsmos/sig_bak_ovr.onnx
    dnsmos_auto_download: bool = False
    dnsmos_device: str = "auto"  # auto | cpu | cuda
    # auto = torch when the device resolves to CUDA, else onnxruntime (the CPU behaviour).
    dnsmos_backend: str = "auto"  # auto | onnxruntime | torch
    # 9.01 s windows per model call. A window costs ~39 GFLOP and ~110 MB of activations
    # (dnsmos_torch docstring), so 16 needs ~1.8 GB of GPU memory plus cuDNN workspace.
    # torch on CPU (only when forced) is fastest at 2-8 and ~5x slower at 16 (M4 Max).
    dnsmos_batch_size: int = 16
    dnsmos_allow_tf32: bool = False  # torch on Ampere+: keep fp32 convolutions by default
    # onnxruntime intra-op threads; 0 = runtime.configure_threads' choice, else ORT default.
    dnsmos_num_threads: int = 0
    min_dnsmos_ovrl: float | None = 3.0
    min_dnsmos_sig: float | None = None
    min_dnsmos_bak: float | None = None

    # Clipping. 0.1 % of samples in flat tops is clearly audible distortion.
    clipping_enabled: bool = True
    clip_abs_threshold: float = 0.999
    clip_plateau_rel: float = 0.99
    clip_flat_tol: float = 1e-5
    clip_min_run: int = 3
    max_clip_abs_ratio: float | None = 0.001
    max_clip_plateau_ratio: float | None = 0.001
    max_clip_plateau_runs: int | None = None

    # SNR. 15 dB WADA only removes clearly noisy clips; clean read speech is usually > 30 dB.
    snr_enabled: bool = True
    min_wada_snr_db: float | None = 15.0
    min_simple_snr_db: float | None = None
    simple_snr_low_pct: float = 10.0
    simple_snr_high_pct: float = 95.0

    # BGM: valleys within 35 dB of the speech level AND peaks persisting in >= 85 % of the
    # valley frames (synthetic: speech 0.60-0.72, held chord 0.96-1.0, white noise 0.29).
    # The rule is off when either of these two is None; tonality is an optional third AND.
    bgm_enabled: bool = True
    bgm_valley_pct: float = 20.0
    bgm_min_valley_rel_db: float | None = -35.0
    bgm_min_valley_persistence: float | None = 0.85
    bgm_min_valley_tonality_db: float | None = None
    # Sound effects: count >= sfx_min_transients AND rate >= sfx_min_transient_rate.
    sfx_min_transient_rate: float | None = 1.0
    sfx_min_transients: int = 3
    sfx_transient_rise_db: float = 20.0

    # Multiple speakers (F0 bimodality over 0.5 s block medians): all conditions must hold.
    # Calibration: single voices (synthetic and demo) gap <= 3.5 st; male -> female demo clip
    # gap 9.7 st / separation 0.93 / switch 0.08; a monotonic 20-st glide gap 10 st but
    # separation 0.76 (uniform = 0.75). The rule is off when the gap threshold is None.
    multi_speaker_enabled: bool = True
    f0_min_hz: float = 60.0
    f0_max_hz: float = 500.0
    f0_voicing_threshold: float = 0.7
    f0_block_s: float = 0.5
    multi_speaker_min_f0_gap_st: float | None = 7.0
    multi_speaker_min_minor_weight: float = 0.2
    multi_speaker_min_separation: float = 0.8
    multi_speaker_max_switch_rate: float = 0.34
    multi_speaker_min_blocks: int = 4
    # Optional speaker embeddings (embed_fn injected into QualityStage); model dependent.
    embed_window_s: float = 2.0
    multi_speaker_min_embed_cos: float | None = None

    def __post_init__(self) -> None:
        if self.dnsmos_device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"dnsmos_device must be auto|cpu|cuda, got {self.dnsmos_device!r}")
        if self.dnsmos_backend not in DNSMOS_BACKENDS:
            raise ValueError(
                f"dnsmos_backend must be one of {DNSMOS_BACKENDS}, got {self.dnsmos_backend!r}"
            )
        if self.dnsmos_batch_size < 1:
            raise ValueError(f"dnsmos_batch_size must be >= 1, got {self.dnsmos_batch_size}")
        for name in ("clip_abs_threshold", "clip_plateau_rel"):
            v = getattr(self, name)
            if not 0.0 < v <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {v}")
        if self.clip_min_run < 2:
            raise ValueError("clip_min_run must be >= 2")
        if not 0.0 <= self.simple_snr_low_pct < self.simple_snr_high_pct <= 100.0:
            raise ValueError("need 0 <= simple_snr_low_pct < simple_snr_high_pct <= 100")
        if not 0.0 < self.bgm_valley_pct < 100.0:
            raise ValueError("bgm_valley_pct must be in (0, 100)")
        if not 0.0 < self.f0_min_hz < self.f0_max_hz < ANALYSIS_SR / 4:
            raise ValueError("need 0 < f0_min_hz < f0_max_hz < 4000")
        if self.embed_window_s <= 0.0 or self.f0_block_s <= 0.0:
            raise ValueError("embed_window_s and f0_block_s must be > 0")

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> QualityConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown quality config keys: {unknown}")
        return cls(**dict(d))

    @property
    def resolved_dnsmos_path(self) -> Path:
        if self.dnsmos_model_path:
            return Path(self.dnsmos_model_path).expanduser()
        return Path(self.model_dir).expanduser() / "dnsmos" / DNSMOS_FILENAME


_REASON_ORDER = (
    "clipping",
    "low_snr",
    "low_dnsmos",
    "bgm_suspected",
    "sfx_suspected",
    "multi_speaker_suspected",
)


class QualityStage:
    """Pipeline stage ``"quality"`` (see the module docstring for the rejection policy).

    ``dnsmos`` may be a :class:`DnsmosP835`, a :class:`DnsmosTorch` or any
    onnxruntime-session-like object (tests inject fakes); otherwise the ONNX file is loaded
    on first use. DNSMOS runs once per ``process`` call over all valid items. ``embed_fn`` maps a
    16 kHz mono window to a speaker embedding. ``timings`` accumulates seconds per check.
    """

    name = "quality"

    def __init__(
        self,
        config: QualityConfig | Mapping[str, Any] | None = None,
        *,
        dnsmos: DnsmosP835 | DnsmosTorch | OnnxSessionLike | None = None,
        embed_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if config is None:
            config = QualityConfig()
        elif not isinstance(config, QualityConfig):
            config = QualityConfig.from_mapping(config)
        self.config = config
        if dnsmos is None or isinstance(dnsmos, DnsmosP835):
            self._dnsmos = dnsmos
        else:
            self._dnsmos = DnsmosP835(dnsmos, batch_size=config.dnsmos_batch_size)
        self.embed_fn = embed_fn
        self.timings: dict[str, float] = {}

    # -- helpers -----------------------------------------------------------
    def _tick(self, key: str, t0: float) -> None:
        self.timings[key] = self.timings.get(key, 0.0) + (time.perf_counter() - t0)

    def _dnsmos_model(self) -> DnsmosP835:
        if self._dnsmos is None:
            cfg = self.config
            path = cfg.resolved_dnsmos_path
            if not path.is_file() and cfg.dnsmos_auto_download and not cfg.dnsmos_model_path:
                path = ensure_dnsmos_model(cfg.model_dir)
            self._dnsmos = DnsmosP835.from_path(
                path,
                device=cfg.dnsmos_device,
                num_threads=cfg.dnsmos_num_threads,
                backend=cfg.dnsmos_backend,
                batch_size=cfg.dnsmos_batch_size,
                allow_tf32=cfg.dnsmos_allow_tf32,
            )
        return self._dnsmos

    # -- stage -------------------------------------------------------------
    def process(self, items: Sequence[Item]) -> None:
        """Validate and resample every item, score DNSMOS for all at once, then judge each."""
        if not self.config.enabled:
            return
        cfg = self.config
        prepared = [p for item in items if (p := self._prepare(item)) is not None]
        scores: list[DnsmosResult | None] = [None] * len(prepared)
        if cfg.dnsmos_enabled and prepared:
            model = self._dnsmos_model()
            t0 = time.perf_counter()
            audios = []
            for _, _, a16 in prepared:
                assert a16 is not None  # resampled whenever DNSMOS is enabled
                audios.append(a16)
            scores = list(model.score_16k_batch(audios))
            self._tick("dnsmos", t0)
        for (item, x, a16), dn in zip(prepared, scores, strict=True):
            self._judge(item, x, a16, dn)

    def _prepare(self, item: Item) -> tuple[Item, np.ndarray, np.ndarray | None] | None:
        """``(item, waveform, 16 kHz copy)``, or ``None`` after rejecting unusable audio."""
        cfg = self.config
        x = np.asarray(item.audio, dtype=np.float32).reshape(-1)
        sr = int(item.sample_rate)
        if x.size == 0 or sr <= 0:
            item.reject(self.name, "empty_audio", num_samples=int(x.size), sample_rate=sr)
            return None
        if not np.all(np.isfinite(x)):
            item.reject(self.name, "non_finite_audio")
            return None
        if not np.any(x != 0.0):
            item.reject(self.name, "empty_audio", num_samples=int(x.size), all_zero=True)
            return None
        a16: np.ndarray | None = None
        if cfg.dnsmos_enabled or cfg.snr_enabled or cfg.bgm_enabled or cfg.multi_speaker_enabled:
            t0 = time.perf_counter()
            a16 = _resample(x, sr, ANALYSIS_SR)
            self._tick("resample", t0)
        return item, x, a16

    def _judge(
        self, item: Item, x: np.ndarray, a16: np.ndarray | None, dn: DnsmosResult | None
    ) -> None:
        cfg = self.config
        failures: list[dict[str, Any]] = []

        def metric(key: str, value: Any) -> None:
            item.set_metric(self.name, key, value)

        def check(
            reason: str, key: str, value: float | None, threshold: float | None, rule: str
        ) -> bool:
            metric(key, value)
            if value is None or threshold is None:
                return False
            bad = value < threshold if rule == "min" else value > threshold
            if bad:
                failures.append(
                    {
                        "reason": reason,
                        "metric": f"{self.name}.{key}",
                        "value": float(value),
                        "threshold": float(threshold),
                        "rule": rule,
                    }
                )
            return bad

        if cfg.clipping_enabled:
            t0 = time.perf_counter()
            cs = clipping_stats(
                x,
                abs_threshold=cfg.clip_abs_threshold,
                plateau_rel=cfg.clip_plateau_rel,
                flat_tol=cfg.clip_flat_tol,
                min_run=cfg.clip_min_run,
            )
            check("clipping", "clip_abs_ratio", cs.abs_ratio, cfg.max_clip_abs_ratio, "max")
            check(
                "clipping",
                "clip_plateau_ratio",
                cs.plateau_ratio,
                cfg.max_clip_plateau_ratio,
                "max",
            )
            check(
                "clipping", "clip_plateau_runs", cs.plateau_runs, cfg.max_clip_plateau_runs, "max"
            )
            metric("clip_plateau_longest", cs.plateau_longest)
            self._tick("clipping", t0)

        if cfg.snr_enabled and a16 is not None:
            t0 = time.perf_counter()
            check("low_snr", "wada_snr_db", wada_snr_db(x), cfg.min_wada_snr_db, "min")
            simple = simple_snr_db(
                a16, ANALYSIS_SR, low_pct=cfg.simple_snr_low_pct, high_pct=cfg.simple_snr_high_pct
            )
            check("low_snr", "simple_snr_db", simple, cfg.min_simple_snr_db, "min")
            self._tick("snr", t0)

        if dn is not None:  # scored for all items in process() (timing key "dnsmos")
            check("low_dnsmos", "dnsmos_ovrl", dn.ovrl, cfg.min_dnsmos_ovrl, "min")
            check("low_dnsmos", "dnsmos_sig", dn.sig, cfg.min_dnsmos_sig, "min")
            check("low_dnsmos", "dnsmos_bak", dn.bak, cfg.min_dnsmos_bak, "min")
            metric("dnsmos_ovrl_raw", dn.ovrl_raw)
            metric("dnsmos_sig_raw", dn.sig_raw)
            metric("dnsmos_bak_raw", dn.bak_raw)
            metric("dnsmos_num_hops", dn.num_hops)
            metric("dnsmos_num_segments", dn.num_segments)

        if cfg.bgm_enabled and a16 is not None:
            t0 = time.perf_counter()
            bf = bgm_features(
                a16, valley_pct=cfg.bgm_valley_pct, transient_rise_db=cfg.sfx_transient_rise_db
            )
            if bf is None:
                for k in (
                    "bgm_valley_rel_db",
                    "bgm_valley_tonality_db",
                    "bgm_valley_persistence",
                    "sfx_transient_count",
                    "sfx_transient_rate",
                ):
                    metric(k, None)
            else:
                metric("bgm_valley_rel_db", bf.valley_rel_db)
                metric("bgm_valley_tonality_db", bf.valley_tonality_db)
                metric("bgm_valley_persistence", bf.valley_persistence)
                metric("sfx_transient_count", bf.transient_count)
                metric("sfx_transient_rate", bf.transient_rate)
                conds = [
                    ("bgm_valley_rel_db", bf.valley_rel_db, cfg.bgm_min_valley_rel_db),
                    (
                        "bgm_valley_persistence",
                        bf.valley_persistence,
                        cfg.bgm_min_valley_persistence,
                    ),
                ]
                if cfg.bgm_min_valley_tonality_db is not None:
                    conds.append(
                        (
                            "bgm_valley_tonality_db",
                            bf.valley_tonality_db,
                            cfg.bgm_min_valley_tonality_db,
                        )
                    )
                if all(thr is not None and value >= thr for _, value, thr in conds):
                    for key, value, thr in conds:
                        failures.append(
                            {
                                "reason": "bgm_suspected",
                                "metric": f"{self.name}.{key}",
                                "value": value,
                                "threshold": thr,
                                "rule": "max_exclusive",
                            }
                        )
                if (
                    cfg.sfx_min_transient_rate is not None
                    and bf.transient_count >= cfg.sfx_min_transients
                    and bf.transient_rate >= cfg.sfx_min_transient_rate
                ):
                    failures.append(
                        {
                            "reason": "sfx_suspected",
                            "metric": f"{self.name}.sfx_transient_rate",
                            "value": bf.transient_rate,
                            "threshold": cfg.sfx_min_transient_rate,
                            "rule": "max_exclusive",
                            "count": bf.transient_count,
                        }
                    )
            self._tick("bgm", t0)

        if cfg.multi_speaker_enabled and a16 is not None:
            t0 = time.perf_counter()
            self._check_multi_speaker(a16, metric, check, failures)
            self._tick("multi_speaker", t0)

        if failures:
            failures.sort(key=lambda f: _REASON_ORDER.index(f["reason"]))
            reasons = list(dict.fromkeys(f["reason"] for f in failures))
            item.reject(self.name, reasons[0], reasons=reasons, failures=failures)
        else:
            item.accept(self.name)

    def _check_multi_speaker(
        self,
        a16: np.ndarray,
        metric: Callable[[str, Any], None],
        check: Callable[[str, str, float | None, float | None, str], bool],
        failures: list[dict[str, Any]],
    ) -> None:
        cfg = self.config
        f0, voiced = estimate_f0(
            a16,
            ANALYSIS_SR,
            f0_min=cfg.f0_min_hz,
            f0_max=cfg.f0_max_hz,
            voicing_threshold=cfg.f0_voicing_threshold,
        )
        block_frames = max(1, int(round(cfg.f0_block_s / 0.010)))
        stats = f0_bimodality(f0, voiced, block_frames=block_frames)
        metric("f0_voiced_frames", int(np.count_nonzero(voiced)))
        names = (
            "f0_voiced_ratio",
            "f0_median_hz",
            "f0_num_blocks",
            "f0_gap_semitones",
            "f0_minor_weight",
            "f0_separation",
            "f0_switch_rate",
        )
        if stats is None:
            for k in names:
                metric(k, None)
        else:
            for k, v in zip(
                names,
                (
                    stats.voiced_ratio,
                    stats.median_hz,
                    stats.num_blocks,
                    stats.gap_semitones,
                    stats.minor_weight,
                    stats.separation,
                    stats.switch_rate,
                ),
                strict=True,
            ):
                metric(k, v)
            if (
                cfg.multi_speaker_min_f0_gap_st is not None
                and stats.num_blocks >= cfg.multi_speaker_min_blocks
                and stats.gap_semitones >= cfg.multi_speaker_min_f0_gap_st
                and stats.minor_weight >= cfg.multi_speaker_min_minor_weight
                and stats.separation >= cfg.multi_speaker_min_separation
                and stats.switch_rate <= cfg.multi_speaker_max_switch_rate
            ):
                failures.append(
                    {
                        "reason": "multi_speaker_suspected",
                        "metric": f"{self.name}.f0_gap_semitones",
                        "value": stats.gap_semitones,
                        "threshold": cfg.multi_speaker_min_f0_gap_st,
                        "rule": "max_exclusive",
                        "minor_weight": stats.minor_weight,
                        "separation": stats.separation,
                        "switch_rate": stats.switch_rate,
                    }
                )
        if self.embed_fn is not None:
            cos = _min_window_cosine(a16, self.embed_fn, cfg.embed_window_s)
            check(
                "multi_speaker_suspected",
                "spk_embed_min_cos",
                cos,
                cfg.multi_speaker_min_embed_cos,
                "min",
            )
