"""Audio stages: resampling, VAD trimming, loudness normalization and length filtering.

Each stage is independent (own config section, own ``enabled`` flag) so that, for example,
a CuteTTS-jp compatible run can keep the original waveform untouched (no trim, no gain)
and only resample to 24 kHz.

Dependencies: torch/torchaudio (resampling, IIR filters) and onnxruntime (Silero VAD).
The Silero VAD v5 ONNX file is 2.3 MB and is downloaded on first use by
:func:`ensure_silero_model` (``model_dir`` in the config, default ``~/.cache/hojo_jp/models``).

Batching: resampling, loudness and the Silero VAD each have a batched path that can run on
a GPU (``device`` in their config section). Utterances of one sample rate are zero-padded
into one tensor; every batched function is tested against its one-utterance reference
(:func:`resample`, :func:`integrated_loudness`, :func:`silero_speech_probs`).
"""

from __future__ import annotations

import functools
import hashlib
import math
import time
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar, overload

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from torch import Tensor
from torchaudio.functional.functional import _get_sinc_resample_kernel

from hojo_jp.data.pipeline.runtime import resolve_device
from hojo_jp.data.pipeline.types import Item

__all__ = [
    "DEFAULT_MODEL_DIR",
    "LengthConfig",
    "LengthStage",
    "LoudnessConfig",
    "LoudnessStage",
    "ResampleConfig",
    "ResampleStage",
    "SILERO_SHA256",
    "SILERO_URL",
    "TrimConfig",
    "TrimStage",
    "ensure_silero_model",
    "from_mapping",
    "integrated_loudness",
    "integrated_loudness_batch",
    "resample",
    "resample_batch",
    "silero_speech_probs",
]

DEFAULT_MODEL_DIR = Path.home() / ".cache" / "hojo_jp" / "models"
SILERO_URL = "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx"
SILERO_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"

C = TypeVar("C")


def from_mapping(cls: type[C], data: Mapping[str, Any] | None) -> C:
    """Build a config dataclass from a mapping, refusing unknown keys (typos)."""
    data = dict(data or {})
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {unknown}; known: {sorted(known)}")
    return cls(**data)


# --- resampling ---------------------------------------------------------------

# torchaudio "kaiser_best" settings (the librosa/resampy equivalent of high quality).
_KAISER_BEST: dict[str, Any] = {
    "lowpass_filter_width": 64,
    "rolloff": 0.9475937167399596,
    "resampling_method": "sinc_interp_kaiser",
    "beta": 14.769656459379492,
}


def resample(
    audio: np.ndarray, orig_sr: int, target_sr: int, *, quality: str = "kaiser_best"
) -> np.ndarray:
    """Band-limited sinc resampling (torchaudio). Returns the input object if rates match."""
    if orig_sr == target_sr:
        return audio
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"invalid sample rates {orig_sr} -> {target_sr}")
    kwargs: dict[str, Any] = dict(_KAISER_BEST) if quality == "kaiser_best" else {}
    with torch.inference_mode():
        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        y = AF.resample(x, int(orig_sr), int(target_sr), **kwargs)
    return y.numpy().astype(np.float32, copy=False)


def _resample_kwargs(quality: str) -> dict[str, Any]:
    """Keyword arguments of ``AF.resample`` for a quality name (its defaults otherwise)."""
    defaults: dict[str, Any] = {
        "lowpass_filter_width": 6,
        "rolloff": 0.99,
        "resampling_method": "sinc_interp_hann",
        "beta": None,
    }
    return {**defaults, **(_KAISER_BEST if quality == "kaiser_best" else {})}


# Total padded samples resampled (or loudness-filtered) in one tensor. 2**24 float32 samples
# are 64 MB (about 6 min at 48 kHz); the im2col blocks below are bounded separately.
DEFAULT_MAX_BATCH_SAMPLES = 1 << 24
_IM2COL_ELEMENTS = 1 << 23


def _length_batches(lengths: Sequence[int], max_samples: int) -> list[list[int]]:
    """Indices grouped by ascending length so that ``rows * longest <= max_samples``.

    Sorting keeps zero padding small; a single utterance longer than the budget is a batch
    of its own. Empty utterances are left out.
    """
    order = sorted((i for i, n in enumerate(lengths) if n > 0), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > max_samples:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def _pad_rows(tensors: Sequence[Tensor], device: torch.device, dtype: torch.dtype) -> Tensor:
    out = torch.zeros(len(tensors), max(t.numel() for t in tensors), dtype=dtype, device=device)
    for row, t in enumerate(tensors):
        out[row, : t.numel()] = t.to(device=device, dtype=dtype)
    return out


def _as_tensor(audio: np.ndarray | Tensor) -> Tensor:
    if isinstance(audio, Tensor):
        return audio.reshape(-1)
    return torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32).reshape(-1))


def _sinc_resample_rows(
    x: Tensor, orig: int, new: int, gcd: int, kernel: Tensor, width: int
) -> Tensor:
    """``AF.resample``'s polyphase conv1d, written as blocked im2col matmuls.

    ``conv1d`` with one input channel, a 100-400 tap kernel and a stride of ``orig`` is
    slow on CPU: on an M4 Max (4 threads, 64 utterances of 2-6 s) 48->24 kHz kaiser_best
    took 714 ms as conv1d and 141 ms as matmul, 44.1->24 kHz 29 ms and 12 ms. The sums are
    the same up to float32 summation order (max |diff| 6.0e-7 on +-0.6 signals).
    """
    o, n = orig // gcd, new // gcd
    taps = kernel.shape[-1]
    weight = kernel[:, 0, :].T.contiguous()  # [taps, n]
    padded = F.pad(x, (width, width + o))
    frames = padded.unfold(-1, taps, o)  # [B, T, taps] (a view)
    rows, n_frames = frames.shape[0], frames.shape[1]
    out = x.new_empty(rows, n_frames, n)
    step = max(1, _IM2COL_ELEMENTS // max(1, rows * taps))
    for s in range(0, n_frames, step):
        out[:, s : s + step] = frames[:, s : s + step] @ weight
    return out.reshape(rows, n_frames * n)


@overload
def resample_batch(
    audios: Sequence[np.ndarray | Tensor],
    orig_sr: int,
    target_sr: int,
    *,
    quality: str = ...,
    device: str | torch.device = ...,
    max_batch_samples: int = ...,
    as_tensor: Literal[False] = False,
) -> list[np.ndarray]: ...


@overload
def resample_batch(
    audios: Sequence[np.ndarray | Tensor],
    orig_sr: int,
    target_sr: int,
    *,
    quality: str = ...,
    device: str | torch.device = ...,
    max_batch_samples: int = ...,
    as_tensor: Literal[True],
) -> list[Tensor]: ...


def resample_batch(
    audios: Sequence[np.ndarray | Tensor],
    orig_sr: int,
    target_sr: int,
    *,
    quality: str = "kaiser_best",
    device: str | torch.device = "cpu",
    max_batch_samples: int = DEFAULT_MAX_BATCH_SAMPLES,
    as_tensor: bool = False,
) -> list[Any]:
    """:func:`resample` for many utterances of one rate, zero-padded into shared tensors.

    ``AF.resample`` pads each signal with ``width`` zeros on the left and ``width + orig``
    on the right and keeps ``ceil(new * len / orig)`` outputs (rates divided by their gcd),
    so the zeros added by batching never reach an utterance's own outputs. Returns float32
    numpy arrays (or float32 tensors on ``device`` with ``as_tensor``), in input order.
    If the rates match, the inputs are returned unchanged (numpy) or as tensors.
    """
    dev = device if isinstance(device, torch.device) else resolve_device(device)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"invalid sample rates {orig_sr} -> {target_sr}")
    if orig_sr == target_sr:
        if as_tensor:
            return [_as_tensor(a).to(device=dev, dtype=torch.float32) for a in audios]
        return [a if isinstance(a, np.ndarray) else a.detach().cpu().numpy() for a in audios]
    tensors = [_as_tensor(a) for a in audios]
    gcd = math.gcd(int(orig_sr), int(target_sr))
    o, n = orig_sr // gcd, target_sr // gcd
    kw = _resample_kwargs(quality)
    # The kernel is computed on CPU in float32 exactly as AF.resample does, then moved.
    kernel, width = _get_sinc_resample_kernel(
        orig_sr,
        target_sr,
        gcd,
        kw["lowpass_filter_width"],
        kw["rolloff"],
        kw["resampling_method"],
        kw["beta"],
        torch.device("cpu"),
        torch.float32,
    )
    kernel = kernel.to(dev)
    out: list[Any] = [
        torch.zeros(0, dtype=torch.float32, device=dev) if as_tensor else np.zeros(0, np.float32)
        for _ in tensors
    ]
    lengths = [t.numel() for t in tensors]
    with torch.inference_mode():
        for idx in _length_batches(lengths, max(1, int(max_batch_samples))):
            x = _pad_rows([tensors[i] for i in idx], dev, torch.float32)
            y = _sinc_resample_rows(x, orig_sr, target_sr, gcd, kernel, width)
            host = None if as_tensor else y.cpu().numpy()
            for row, i in enumerate(idx):
                keep = int(math.ceil(n * lengths[i] / o))
                if as_tensor:
                    out[i] = y[row, :keep].clone()
                else:
                    assert host is not None
                    out[i] = np.ascontiguousarray(host[row, :keep], dtype=np.float32)
    return out


@dataclass
class ResampleConfig:
    enabled: bool = True
    target_sample_rate: int = 24000
    quality: str = "kaiser_best"  # or "default" (torchaudio default, faster)
    # Reject sources whose original rate is below this (e.g. 16 kHz broadcast audio lacks
    # the 8-12 kHz band). None keeps everything; the original rate is always recorded.
    min_source_sample_rate: int | None = None
    device: str = "cpu"  # auto | cpu | cuda (runtime.resolve_device)
    # Padded samples per batched resampling call (memory bound, see resample_batch).
    max_batch_samples: int = DEFAULT_MAX_BATCH_SAMPLES

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> ResampleConfig:
        return from_mapping(cls, data)


class ResampleStage:
    name = "resample"

    def __init__(self, config: ResampleConfig) -> None:
        self.config = config
        self.timings: dict[str, float] = {}
        self.device = resolve_device(config.device)

    def process(self, items: Sequence[Item]) -> None:
        t0 = time.perf_counter()
        cfg = self.config
        by_rate: dict[int, list[Item]] = {}
        for item in items:
            sr = item.sample_rate
            item.set_metric(self.name, "source_sample_rate", item.orig_sample_rate)
            if cfg.min_source_sample_rate is not None and sr < cfg.min_source_sample_rate:
                item.reject(
                    self.name,
                    "low_sample_rate",
                    sample_rate=sr,
                    min_sample_rate=cfg.min_source_sample_rate,
                )
                continue
            by_rate.setdefault(sr, []).append(item)
        for sr, group in by_rate.items():
            audios = resample_batch(
                [it.audio for it in group],
                sr,
                cfg.target_sample_rate,
                quality=cfg.quality,
                device=self.device,
                max_batch_samples=cfg.max_batch_samples,
            )
            for item, audio in zip(group, audios, strict=True):
                item.audio = audio
                item.sample_rate = cfg.target_sample_rate
                item.accept(self.name)
        self.timings["resample"] = self.timings.get("resample", 0.0) + time.perf_counter() - t0


# --- loudness (ITU-R BS.1770-4) -------------------------------------------------


def _k_weighting(sr: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-weighting biquads (high shelf + high pass) for any sample rate.

    Same parametrization as pyloudnorm (bilinear transform of the analog prototypes), which
    reproduces the 48 kHz coefficients given in BS.1770.
    """

    def shelf(g: float, q: float, fc: float) -> tuple[np.ndarray, np.ndarray]:
        a_ = 10 ** (g / 40.0)
        w0 = 2.0 * math.pi * (fc / sr)
        alpha = math.sin(w0) / (2.0 * q)
        b0 = a_ * ((a_ + 1) + (a_ - 1) * math.cos(w0) + 2 * math.sqrt(a_) * alpha)
        b1 = -2 * a_ * ((a_ - 1) + (a_ + 1) * math.cos(w0))
        b2 = a_ * ((a_ + 1) + (a_ - 1) * math.cos(w0) - 2 * math.sqrt(a_) * alpha)
        a0 = (a_ + 1) - (a_ - 1) * math.cos(w0) + 2 * math.sqrt(a_) * alpha
        a1 = 2 * ((a_ - 1) - (a_ + 1) * math.cos(w0))
        a2 = (a_ + 1) - (a_ - 1) * math.cos(w0) - 2 * math.sqrt(a_) * alpha
        return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0

    def high_pass(q: float, fc: float) -> tuple[np.ndarray, np.ndarray]:
        w0 = 2.0 * math.pi * (fc / sr)
        alpha = math.sin(w0) / (2.0 * q)
        b0 = (1 + math.cos(w0)) / 2
        b1 = -(1 + math.cos(w0))
        b2 = (1 + math.cos(w0)) / 2
        a0 = 1 + alpha
        a1 = -2 * math.cos(w0)
        a2 = 1 - alpha
        return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0

    return [shelf(4.0, 1 / math.sqrt(2), 1500.0), high_pass(0.5, 38.0)]


def _k_filter(x: Tensor, sr: int) -> Tensor:
    """K-weighting along the last axis with the IIR biquads (float64, zero initial state)."""
    for b, a in _k_weighting(sr):
        x = AF.lfilter(
            x,
            torch.from_numpy(a).to(x.device),
            torch.from_numpy(b).to(x.device),
            clamp=False,
        )
    return x


def _blocks(sr: int) -> tuple[int, int]:
    """400 ms gating blocks with 75 % overlap: (block, step) in samples."""
    return int(round(0.4 * sr)), int(round(0.1 * sr))


def _gated_lufs(z: np.ndarray) -> float:
    """BS.1770-4 gating (-70 LUFS absolute, -10 LU relative) of block mean squares ``z``."""
    if z.size == 0:
        return float("-inf")
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10.0 * np.log10(z)
    gated = z[lk >= -70.0]
    if gated.size == 0:
        return float("-inf")
    rel = -0.691 + 10.0 * np.log10(np.mean(gated)) - 10.0
    gated = z[(lk >= -70.0) & (lk >= rel)]
    if gated.size == 0:
        return float("-inf")
    return float(-0.691 + 10.0 * np.log10(np.mean(gated)))


def integrated_loudness(audio: np.ndarray, sr: int) -> float:
    """Gated integrated loudness in LUFS (mono, BS.1770-4). ``-inf`` for silence/too short."""
    block, step = _blocks(sr)
    if len(audio) < block:  # also avoids lfilter's error on empty input
        return float("-inf")
    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float64))
    with torch.inference_mode():
        y = _k_filter(x, sr).numpy()
    n_blocks = 1 + (len(y) - block) // step
    sq = np.concatenate([[0.0], np.cumsum(y * y)])
    starts = np.arange(n_blocks) * step
    z = (sq[starts + block] - sq[starts]) / block
    return _gated_lufs(z)


# Length of the truncated K-weighting impulse response used by the FFT path. Both biquads
# are stable with poles well inside the unit circle; the slowest is the 38 Hz, Q=0.5 high
# pass (a double real pole, radius ~= 1 - 2*pi*38/sr). Its tail beyond 0.5 s is below
# 1e-45 of the peak at every rate (exp(-2*pi*38*0.5) = 6.6e-53 times a polynomial factor),
# far below float64 resolution, so truncation does not change the LUFS (measured max
# |diff| vs the IIR path: 9e-12 dB, from FFT rounding).
_K_IMPULSE_SEC = 0.5


@functools.lru_cache(maxsize=16)
def _k_impulse(sr: int) -> np.ndarray:
    n = max(1, int(round(_K_IMPULSE_SEC * sr)))
    delta = torch.zeros(n, dtype=torch.float64)
    delta[0] = 1.0
    with torch.inference_mode():
        return _k_filter(delta, sr).numpy()


def _k_filter_fft(x: Tensor, sr: int) -> Tensor:
    """K-weighting of the rows of ``x`` [B, T] (float64) by FFT convolution."""
    h = torch.from_numpy(_k_impulse(sr)).to(x.device)
    length = x.shape[-1]
    n_fft = 1 << max(0, math.ceil(math.log2(length + h.numel() - 1)))
    spec = torch.fft.rfft(x, n_fft) * torch.fft.rfft(h, n_fft)
    return torch.fft.irfft(spec, n_fft)[..., :length]


def integrated_loudness_batch(
    audios: Sequence[np.ndarray | Tensor],
    sr: int,
    device: str | torch.device = "cpu",
    *,
    method: str = "auto",
    max_batch_samples: int = DEFAULT_MAX_BATCH_SAMPLES,
) -> list[float]:
    """:func:`integrated_loudness` of many utterances of one rate, zero-padded into batches.

    ``method``: ``lfilter`` runs the two IIR biquads over the batch (``AF.lfilter`` loops
    over time but vectorizes over rows: on an M4 Max, 64 x 2-6 s at 24 kHz took 55 ms vs
    66 ms one utterance at a time, max |diff| 5e-15 dB); ``fft`` convolves with the truncated
    impulse response (float64; 113 ms on that CPU, but no time-sequential loop, which is
    what a GPU needs). ``auto`` = ``lfilter`` on CPU, ``fft`` elsewhere. Block energies are
    computed on the device and the gating is the same code as :func:`integrated_loudness`.
    """
    dev = device if isinstance(device, torch.device) else resolve_device(device)
    if method == "auto":
        method = "lfilter" if dev.type == "cpu" else "fft"
    if method not in ("lfilter", "fft"):
        raise ValueError(f"method must be auto|lfilter|fft, got {method!r}")
    tensors = [_as_tensor(a) for a in audios]
    lengths = [t.numel() for t in tensors]
    out = [float("-inf")] * len(tensors)
    block, step = _blocks(sr)
    with torch.inference_mode():
        for idx in _length_batches(lengths, max(1, int(max_batch_samples))):
            idx = [i for i in idx if lengths[i] >= block]
            if not idx:
                continue
            x = _pad_rows([tensors[i] for i in idx], dev, torch.float64)
            y = _k_filter(x, sr) if method == "lfilter" else _k_filter_fft(x, sr)
            sq = F.pad(torch.cumsum(y * y, dim=-1), (1, 0))
            n_blocks = [1 + (lengths[i] - block) // step for i in idx]
            starts = torch.arange(max(n_blocks), device=dev) * step
            z = ((sq[:, starts + block] - sq[:, starts]) / block).cpu().numpy()
            for row, i in enumerate(idx):
                out[i] = _gated_lufs(z[row, : n_blocks[row]])
    return out


@dataclass
class LoudnessConfig:
    enabled: bool = True
    target_lufs: float = -23.0
    # Peak ceiling after gain. The gain is reduced (never clipped/limited) to respect it.
    max_peak_dbfs: float = -1.0
    # Signals quieter than this after gating are rejected as "silent".
    min_input_lufs: float = -70.0
    max_gain_db: float = 40.0
    device: str = "cpu"  # auto | cpu | cuda (runtime.resolve_device)
    max_batch_samples: int = DEFAULT_MAX_BATCH_SAMPLES

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> LoudnessConfig:
        return from_mapping(cls, data)


class LoudnessStage:
    name = "loudness"

    def __init__(self, config: LoudnessConfig) -> None:
        self.config = config
        self.timings: dict[str, float] = {}
        self.device = resolve_device(config.device)

    def _loudness(self, items: Sequence[Item]) -> list[float]:
        by_rate: dict[int, list[int]] = {}
        for i, item in enumerate(items):
            by_rate.setdefault(item.sample_rate, []).append(i)
        out = [float("-inf")] * len(items)
        for sr, idx in by_rate.items():
            values = integrated_loudness_batch(
                [items[i].audio for i in idx],
                sr,
                self.device,
                max_batch_samples=self.config.max_batch_samples,
            )
            for i, v in zip(idx, values, strict=True):
                out[i] = v
        return out

    def process(self, items: Sequence[Item]) -> None:
        t0 = time.perf_counter()
        cfg = self.config
        ceiling = 10 ** (cfg.max_peak_dbfs / 20.0)
        for item, lufs in zip(items, self._loudness(items), strict=True):
            peak = float(np.max(np.abs(item.audio))) if item.audio.size else 0.0
            item.set_metric(self.name, "peak_before_norm", peak)
            item.set_metric(self.name, "input_lufs", lufs if math.isfinite(lufs) else None)
            if not math.isfinite(lufs) or lufs < cfg.min_input_lufs:
                item.reject(self.name, "silent", input_lufs=lufs if math.isfinite(lufs) else None)
                continue
            gain_db = min(cfg.target_lufs - lufs, cfg.max_gain_db)
            gain = 10 ** (gain_db / 20.0)
            limited = peak * gain > ceiling
            if limited:
                gain = ceiling / peak
                gain_db = 20.0 * math.log10(gain)
            item.audio = (item.audio * np.float32(gain)).astype(np.float32, copy=False)
            item.set_metric(self.name, "gain_db", gain_db)
            item.set_metric(self.name, "peak_limited", bool(limited))
            item.accept(self.name)
        self.timings["loudness"] = self.timings.get("loudness", 0.0) + time.perf_counter() - t0


# --- trimming -------------------------------------------------------------------


class OnnxLikeSession(Protocol):
    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> Sequence[Any]: ...


class SpeechProbModel(Protocol):
    """What TrimStage needs from :class:`~hojo_jp.data.pipeline.silero_torch.SileroVadTorch`."""

    def speech_probs(self, audios_16k: Sequence[np.ndarray | Tensor]) -> list[np.ndarray]: ...


def ensure_silero_model(model_dir: str | Path | None = None) -> Path:
    """Return the cached Silero VAD v5.1.2 ONNX path, downloading it (2.3 MB) if missing."""
    path = Path(model_dir or DEFAULT_MODEL_DIR).expanduser() / "silero_vad.onnx"
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".onnx.part")
    urllib.request.urlretrieve(SILERO_URL, tmp)  # noqa: S310 - fixed https URL
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != SILERO_SHA256:
        tmp.unlink()
        raise RuntimeError(f"silero_vad.onnx sha256 mismatch: {digest}")
    tmp.rename(path)
    return path


_SILERO_SR = 16000
_SILERO_CHUNK = 512
_SILERO_CONTEXT = 64


def silero_speech_probs(
    session: OnnxLikeSession, audios_16k: Sequence[np.ndarray]
) -> list[np.ndarray]:
    """Per-32 ms speech probabilities for several 16 kHz signals, run as one batch.

    Mirrors ``OnnxWrapper.__call__`` of silero-vad v5 (64-sample context prepended to each
    512-sample chunk, recurrent state carried between chunks).
    """
    if not audios_16k:
        return []
    n_chunks = [int(math.ceil(len(a) / _SILERO_CHUNK)) for a in audios_16k]
    total = max(n_chunks)
    batch = len(audios_16k)
    padded = np.zeros((batch, total * _SILERO_CHUNK), dtype=np.float32)
    for i, a in enumerate(audios_16k):
        padded[i, : len(a)] = a
    state = np.zeros((2, batch, 128), dtype=np.float32)
    context = np.zeros((batch, _SILERO_CONTEXT), dtype=np.float32)
    sr = np.array(_SILERO_SR, dtype=np.int64)
    probs = np.zeros((batch, total), dtype=np.float32)
    for c in range(total):
        chunk = padded[:, c * _SILERO_CHUNK : (c + 1) * _SILERO_CHUNK]
        x = np.concatenate([context, chunk], axis=1)
        out, state = session.run(None, {"input": x, "state": state, "sr": sr})[:2]
        probs[:, c] = np.asarray(out).reshape(batch)
        context = x[:, -_SILERO_CONTEXT:]
    return [probs[i, : n_chunks[i]] for i in range(batch)]


def _energy_activity(audio: np.ndarray, sr: int, frame_sec: float, rel_db: float, abs_db: float):
    frame = max(1, int(sr * frame_sec))
    n = int(math.ceil(len(audio) / frame))
    pad = np.zeros(n * frame, dtype=np.float32)
    pad[: len(audio)] = audio
    rms = np.sqrt(np.mean(pad.reshape(n, frame) ** 2, axis=1) + 1e-20)
    db = 20 * np.log10(rms)
    active = (db >= db.max() - rel_db) & (db >= abs_db)
    return active, frame


@dataclass
class TrimConfig:
    enabled: bool = True
    method: str = "silero"  # "silero" | "energy"
    threshold: float = 0.5  # Silero speech probability
    margin_sec: float = 0.15  # silence kept before the first / after the last speech
    # energy method: frame active if within rel_db of the loudest frame and above abs_db
    energy_frame_sec: float = 0.02
    energy_rel_db: float = 40.0
    energy_abs_db: float = -60.0
    min_speech_sec: float = 0.1  # less detected speech than this -> "no_speech"
    model_path: str | None = None
    model_dir: str | None = None
    batch_size: int = 64
    # Silero runtime: "torch" (silero_torch, batched over chunks; resampling to 16 kHz is
    # batched on the same device), "onnxruntime" (one ORT call per 32 ms chunk, CPU), or
    # "auto". auto = torch, except onnxruntime when a session is injected. Measured on an
    # M4 Max CPU (64 utterances, 258 s of 16 kHz audio): onnxruntime 0.62 s (1 thread) /
    # 0.41 s (4), torch 0.10 s (1 thread) / 0.08 s (4), so torch is faster on CPU too and
    # auto does not depend on the device. Probabilities differ by <= 4.2e-7.
    backend: str = "auto"
    device: str = "auto"  # torch backend only: auto | cpu | cuda (runtime.resolve_device)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> TrimConfig:
        cfg = from_mapping(cls, data)
        if cfg.method not in {"silero", "energy"}:
            raise ValueError(f"TrimConfig.method must be silero|energy, got {cfg.method!r}")
        if cfg.backend not in {"auto", "onnxruntime", "torch"}:
            raise ValueError(
                f"TrimConfig.backend must be auto|onnxruntime|torch, got {cfg.backend!r}"
            )
        return cfg


class TrimStage:
    """Cut leading and trailing non-speech (internal pauses are kept)."""

    name = "trim"

    def __init__(
        self,
        config: TrimConfig,
        *,
        vad_session: OnnxLikeSession | None = None,
        vad_model: SpeechProbModel | None = None,
    ) -> None:
        self.config = config
        self.timings: dict[str, float] = {}
        self._session = vad_session
        self._model = vad_model
        self.device = resolve_device(config.device)
        backend = config.backend
        if backend == "auto":
            backend = "onnxruntime" if vad_session is not None else "torch"
        self.backend = backend
        if config.method != "silero":
            return
        if backend == "torch" and self._model is None:
            from hojo_jp.data.pipeline.silero_torch import SileroVadTorch

            self._model = SileroVadTorch.from_onnx(self._model_path(), self.device)
        elif backend == "onnxruntime" and self._session is None:
            import onnxruntime as ort

            path = self._model_path()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )

    def _model_path(self) -> Path:
        cfg = self.config
        if cfg.model_path:
            return Path(cfg.model_path).expanduser()
        return ensure_silero_model(cfg.model_dir)

    def _silero_probs(self, items: Sequence[Item]) -> list[np.ndarray]:
        if self.backend == "onnxruntime":
            assert self._session is not None
            audios = [
                resample(it.audio, it.sample_rate, _SILERO_SR, quality="default") for it in items
            ]
            return silero_speech_probs(self._session, audios)
        assert self._model is not None
        # 16 kHz conversion batched per source rate, on the VAD's device.
        audios_16k: list[Any] = [None] * len(items)
        by_rate: dict[int, list[int]] = {}
        for i, it in enumerate(items):
            by_rate.setdefault(it.sample_rate, []).append(i)
        for sr, idx in by_rate.items():
            converted = resample_batch(
                [items[i].audio for i in idx],
                sr,
                _SILERO_SR,
                quality="default",
                device=self.device,
                as_tensor=True,
            )
            for i, a in zip(idx, converted, strict=True):
                audios_16k[i] = a
        return self._model.speech_probs(audios_16k)

    def _activity(self, items: Sequence[Item]) -> list[tuple[np.ndarray, int, int]]:
        """(active frames, frame length in item samples) per item."""
        cfg = self.config
        if cfg.method == "energy":
            out = []
            for it in items:
                act, frame = _energy_activity(
                    it.audio,
                    it.sample_rate,
                    cfg.energy_frame_sec,
                    cfg.energy_rel_db,
                    cfg.energy_abs_db,
                )
                out.append((act, frame, it.sample_rate))
            return out
        probs = self._silero_probs(items)
        return [(p >= cfg.threshold, _SILERO_CHUNK, _SILERO_SR) for p in probs]

    def process(self, items: Sequence[Item]) -> None:
        t0 = time.perf_counter()
        cfg = self.config
        for start in range(0, len(items), max(1, cfg.batch_size)):
            batch = items[start : start + cfg.batch_size]
            for item, (active, frame, frame_sr) in zip(batch, self._activity(batch), strict=True):
                speech_sec = float(active.sum()) * frame / frame_sr
                item.set_metric(self.name, "speech_sec", speech_sec)
                if speech_sec < cfg.min_speech_sec:
                    item.reject(self.name, "no_speech", speech_sec=speech_sec)
                    continue
                idx = np.flatnonzero(active)
                scale = item.sample_rate / frame_sr
                margin = int(cfg.margin_sec * item.sample_rate)
                n = len(item.audio)
                begin = max(0, int(idx[0] * frame * scale) - margin)
                end = min(n, int((idx[-1] + 1) * frame * scale) + margin)
                item.set_metric(self.name, "leading_sec", begin / item.sample_rate)
                item.set_metric(self.name, "trailing_sec", (n - end) / item.sample_rate)
                item.audio = item.audio[begin:end]
                item.accept(self.name)
        self.timings["trim"] = self.timings.get("trim", 0.0) + time.perf_counter() - t0


# --- length ---------------------------------------------------------------------


@dataclass
class LengthConfig:
    enabled: bool = True
    min_sec: float = 1.0
    max_sec: float = 20.0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> LengthConfig:
        return from_mapping(cls, data)


class LengthStage:
    name = "length"

    def __init__(self, config: LengthConfig) -> None:
        self.config = config
        self.timings: dict[str, float] = {}

    def process(self, items: Sequence[Item]) -> None:
        for item in items:
            d = item.duration
            item.set_metric(self.name, "duration", d)
            if d < self.config.min_sec:
                item.reject(self.name, "too_short", duration=d, min_sec=self.config.min_sec)
            elif d > self.config.max_sec:
                item.reject(self.name, "too_long", duration=d, max_sec=self.config.max_sec)
            else:
                item.accept(self.name)
