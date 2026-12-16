"""Audio stages: resampling, VAD trimming, loudness normalization and length filtering.

Each stage is independent (own config section, own ``enabled`` flag) so that, for example,
a CuteTTS-jp compatible run can keep the original waveform untouched (no trim, no gain)
and only resample to 24 kHz.

Dependencies: torch/torchaudio (resampling, IIR filters) and onnxruntime (Silero VAD).
The Silero VAD v5 ONNX file is 2.3 MB and is downloaded on first use by
:func:`ensure_silero_model` (``model_dir`` in the config, default ``~/.cache/hojo_jp/models``).
"""

from __future__ import annotations

import hashlib
import math
import time
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Protocol, TypeVar

import numpy as np
import torch
import torchaudio.functional as AF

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
    "resample",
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


@dataclass
class ResampleConfig:
    enabled: bool = True
    target_sample_rate: int = 24000
    quality: str = "kaiser_best"  # or "default" (torchaudio default, faster)
    # Reject sources whose original rate is below this (e.g. 16 kHz broadcast audio lacks
    # the 8-12 kHz band). None keeps everything; the original rate is always recorded.
    min_source_sample_rate: int | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> ResampleConfig:
        return from_mapping(cls, data)


class ResampleStage:
    name = "resample"

    def __init__(self, config: ResampleConfig) -> None:
        self.config = config
        self.timings: dict[str, float] = {}

    def process(self, items: Sequence[Item]) -> None:
        t0 = time.perf_counter()
        cfg = self.config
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
            item.audio = resample(item.audio, sr, cfg.target_sample_rate, quality=cfg.quality)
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


def integrated_loudness(audio: np.ndarray, sr: int) -> float:
    """Gated integrated loudness in LUFS (mono, BS.1770-4). ``-inf`` for silence/too short."""
    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float64))
    with torch.inference_mode():
        for b, a in _k_weighting(sr):
            x = AF.lfilter(
                x,
                torch.from_numpy(a),
                torch.from_numpy(b),
                clamp=False,
            )
    y = x.numpy()
    block = int(round(0.4 * sr))
    step = int(round(0.1 * sr))
    if len(y) < block:
        return float("-inf")
    n_blocks = 1 + (len(y) - block) // step
    sq = np.concatenate([[0.0], np.cumsum(y * y)])
    starts = np.arange(n_blocks) * step
    z = (sq[starts + block] - sq[starts]) / block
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


@dataclass
class LoudnessConfig:
    enabled: bool = True
    target_lufs: float = -23.0
    # Peak ceiling after gain. The gain is reduced (never clipped/limited) to respect it.
    max_peak_dbfs: float = -1.0
    # Signals quieter than this after gating are rejected as "silent".
    min_input_lufs: float = -70.0
    max_gain_db: float = 40.0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> LoudnessConfig:
        return from_mapping(cls, data)


class LoudnessStage:
    name = "loudness"

    def __init__(self, config: LoudnessConfig) -> None:
        self.config = config
        self.timings: dict[str, float] = {}

    def process(self, items: Sequence[Item]) -> None:
        t0 = time.perf_counter()
        cfg = self.config
        ceiling = 10 ** (cfg.max_peak_dbfs / 20.0)
        for item in items:
            peak = float(np.max(np.abs(item.audio))) if item.audio.size else 0.0
            item.set_metric(self.name, "peak_before_norm", peak)
            lufs = integrated_loudness(item.audio, item.sample_rate)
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

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> TrimConfig:
        cfg = from_mapping(cls, data)
        if cfg.method not in {"silero", "energy"}:
            raise ValueError(f"TrimConfig.method must be silero|energy, got {cfg.method!r}")
        return cfg


class TrimStage:
    """Cut leading and trailing non-speech (internal pauses are kept)."""

    name = "trim"

    def __init__(self, config: TrimConfig, *, vad_session: OnnxLikeSession | None = None) -> None:
        self.config = config
        self.timings: dict[str, float] = {}
        self._session = vad_session
        if config.method == "silero" and self._session is None:
            import onnxruntime as ort

            path = (
                Path(config.model_path).expanduser()
                if config.model_path
                else ensure_silero_model(config.model_dir)
            )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )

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
        assert self._session is not None
        audios = [resample(it.audio, it.sample_rate, _SILERO_SR, quality="default") for it in items]
        probs = silero_speech_probs(self._session, audios)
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
