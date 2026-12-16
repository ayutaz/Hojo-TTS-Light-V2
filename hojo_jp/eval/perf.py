"""Inference performance harness: RTF, First Audio Latency and peak memory per call.

* ``wall_s`` is the end-to-end time of one synthesizer call (for streaming outputs: until
  the last chunk is consumed). It includes reference-audio registration, so it is slightly
  pessimistic compared to the upstream ``synthesis_seconds`` clock.
* ``first_audio_s`` (First Audio Latency) is the time until the first non-empty chunk is
  received; for a non-streaming output it equals ``wall_s``.
* ``rtf`` is ``wall_s / audio_s``. ``PerfSummary.rtf_overall`` is total wall / total audio
  (the definition used in the Hojo-TTS-Light V2 paper).
* Peak RAM is the process RSS sampled by a background thread (psutil). Peak VRAM uses
  ``torch.cuda.max_memory_allocated`` on CUDA and samples
  ``torch.mps.driver_allocated_memory`` on MPS; otherwise it is ``None``. torch is only
  touched when the device is CUDA / MPS.
* Percentiles use numpy's ``linear`` method and work for any number of samples.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .synth import Synthesizer, collect_audio

_MB = float(2**20)


@dataclass
class PerfRecord:
    """One measured synthesizer call."""

    text: str
    n_chars: int
    audio_s: float
    wall_s: float
    rtf: float | None
    first_audio_s: float | None
    peak_rss_mb: float | None
    peak_vram_mb: float | None
    error: str | None
    n_chunks: int = 0
    # Copy of ``synth.last_metrics`` after the call when the adapter provides one (Hojo
    # adapters: upstream frames / stop_reason / registration_seconds / first_pcm_seconds).
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass
class PerfSummary:
    """Aggregate over the measured (non-warm-up) records."""

    n: int
    n_ok: int
    n_failed: int
    rtf_mean: float | None
    rtf_p50: float | None
    rtf_p95: float | None
    rtf_overall: float | None
    fal_mean: float | None
    fal_p50: float | None
    fal_p95: float | None
    fal_p99: float | None
    peak_rss_mb: float | None
    peak_vram_mb: float | None
    total_audio_s: float
    total_wall_s: float

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass
class PerfReport:
    records: list[PerfRecord]
    summary: PerfSummary
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": _json_safe(dict(self.config)),
            "summary": self.summary.to_dict(),
            "records": [r.to_dict() for r in self.records],
        }


# -- statistics ----------------------------------------------------------------------------


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q, method="linear"))


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _max_or_none(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return max(present) if present else None


def summarize(records: Sequence[PerfRecord]) -> PerfSummary:
    """Aggregate records (failed calls only count towards ``n_failed``)."""
    ok = [r for r in records if r.error is None]
    rtfs = [r.rtf for r in ok if r.rtf is not None]
    fals = [r.first_audio_s for r in ok if r.first_audio_s is not None]
    total_audio = float(sum(r.audio_s for r in ok))
    total_wall = float(sum(r.wall_s for r in ok))
    return PerfSummary(
        n=len(records),
        n_ok=len(ok),
        n_failed=len(records) - len(ok),
        rtf_mean=_mean(rtfs),
        rtf_p50=_percentile(rtfs, 50),
        rtf_p95=_percentile(rtfs, 95),
        rtf_overall=total_wall / total_audio if total_audio > 0 else None,
        fal_mean=_mean(fals),
        fal_p50=_percentile(fals, 50),
        fal_p95=_percentile(fals, 95),
        fal_p99=_percentile(fals, 99),
        peak_rss_mb=_max_or_none(r.peak_rss_mb for r in records),
        peak_vram_mb=_max_or_none(r.peak_vram_mb for r in records),
        total_audio_s=total_audio,
        total_wall_s=total_wall,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if value is None or isinstance(value, str | int | bool):
        return value
    return str(value)


# -- memory monitoring ---------------------------------------------------------------------


def _resolve_device(synth: object, device: str) -> str:
    """``auto`` -> the synthesizer's ``device`` attribute, else whatever torch already uses."""
    if device != "auto":
        return str(device).split(":", 1)[0]
    attr = getattr(synth, "device", None)
    if attr is not None:
        return str(attr).split(":", 1)[0]
    torch = sys.modules.get("torch")  # never import torch just to find out
    if torch is not None:
        try:
            if torch.cuda.is_available():
                return "cuda"
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return "mps"
        except Exception:  # pragma: no cover - defensive
            pass
    return "cpu"


class _MemoryMonitor:
    """Track peak RSS (and VRAM) between :meth:`start` and :meth:`stop`."""

    def __init__(self, device: str, interval_s: float) -> None:
        self.device = device
        self.interval_s = max(float(interval_s), 0.001)
        self._process: Any = None
        try:
            import psutil

            self._process = psutil.Process()
        except Exception:  # psutil missing: RSS is reported as None
            self._process = None
        self._torch: Any = None
        if device in ("cuda", "mps"):
            try:
                import torch

                ok = (
                    torch.cuda.is_available()
                    if device == "cuda"
                    else torch.backends.mps.is_available()
                )
                self._torch = torch if ok else None
            except Exception:
                self._torch = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_rss = 0
        self._peak_mps = 0

    def _sample(self) -> None:
        if self._process is not None:
            try:
                self._peak_rss = max(self._peak_rss, int(self._process.memory_info().rss))
            except Exception:
                pass
        if self._torch is not None and self.device == "mps":
            try:
                self._peak_mps = max(self._peak_mps, int(self._torch.mps.driver_allocated_memory()))
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def start(self) -> None:
        self._peak_rss = 0
        self._peak_mps = 0
        if self._torch is not None and self.device == "cuda":
            self._torch.cuda.synchronize()
            self._torch.cuda.reset_peak_memory_stats()
        self._sample()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="perf-memory", daemon=True)
        self._thread.start()

    def stop(self) -> tuple[float | None, float | None]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._sample()
        rss = self._peak_rss / _MB if self._process is not None else None
        vram: float | None = None
        if self._torch is not None:
            if self.device == "cuda":
                self._torch.cuda.synchronize()
                vram = float(self._torch.cuda.max_memory_allocated()) / _MB
            elif self.device == "mps":
                vram = self._peak_mps / _MB
        return rss, vram


# -- measurement ---------------------------------------------------------------------------


def _is_full_array(output: Any) -> bool:
    return isinstance(output, np.ndarray) or hasattr(output, "__array__")


def _run_one(
    synth: Synthesizer,
    text: str,
    *,
    reference_audio: str | None,
    seed: int | None,
    sample_rate: int,
    monitor: _MemoryMonitor | None,
) -> PerfRecord:
    error: str | None = None
    audio = np.zeros(0, dtype=np.float32)
    first: float | None = None
    n_chunks = 0
    if monitor is not None:
        monitor.start()
    started = time.perf_counter()
    try:
        output = synth(text, reference_audio=reference_audio, seed=seed)
        if _is_full_array(output):  # non-streaming: first audio == whole call (set below)
            audio = collect_audio(np.asarray(output))
            n_chunks = 1
        else:
            parts: list[np.ndarray] = []
            try:
                for chunk in output:
                    piece = collect_audio(np.asarray(chunk))
                    if piece.size == 0:
                        continue
                    if first is None:
                        first = time.perf_counter() - started
                    parts.append(piece)
            finally:
                close = getattr(output, "close", None)
                if callable(close):
                    close()
            n_chunks = len(parts)
            audio = collect_audio(parts)
    except Exception as exc:  # recorded, measurement goes on
        error = f"{type(exc).__name__}: {exc}"
    wall = time.perf_counter() - started
    rss, vram = monitor.stop() if monitor is not None else (None, None)
    last = getattr(synth, "last_metrics", None)
    extra = _json_safe(dict(last)) if isinstance(last, Mapping) else None

    audio_s = float(audio.size) / float(sample_rate) if error is None else 0.0
    if error is not None:
        rtf = first = None
    else:
        if first is None:
            first = wall
        rtf = wall / audio_s if audio_s > 0 else None
    return PerfRecord(
        text=text,
        n_chars=len(text),
        audio_s=audio_s,
        wall_s=wall,
        rtf=rtf,
        first_audio_s=first,
        peak_rss_mb=rss,
        peak_vram_mb=vram,
        error=error,
        n_chunks=n_chunks,
        extra=extra,
    )


def measure(
    synth: Synthesizer,
    texts: Sequence[str],
    *,
    warmup: int = 1,
    repeats: int = 1,
    reference_audio: str | None = None,
    seed: int | None = None,
    track_memory: bool = True,
    device: str = "auto",
    sample_interval_s: float = 0.01,
) -> PerfReport:
    """Time ``synth`` on every text ``repeats`` times after ``warmup`` untimed calls.

    Warm-up calls cycle through ``texts``; their results (and failures) are discarded.
    Exceptions during measured calls are stored in ``PerfRecord.error``.
    """
    texts = list(texts)
    sample_rate = int(synth.sample_rate)
    resolved = _resolve_device(synth, device)
    for i in range(max(int(warmup), 0) if texts else 0):
        _run_one(
            synth,
            texts[i % len(texts)],
            reference_audio=reference_audio,
            seed=seed,
            sample_rate=sample_rate,
            monitor=None,
        )
    monitor = _MemoryMonitor(resolved, sample_interval_s) if track_memory else None
    records = [
        _run_one(
            synth,
            text,
            reference_audio=reference_audio,
            seed=seed,
            sample_rate=sample_rate,
            monitor=monitor,
        )
        for _ in range(max(int(repeats), 1))
        for text in texts
    ]
    config = {
        "n_texts": len(texts),
        "warmup": int(warmup),
        "repeats": int(repeats),
        "device": resolved,
        "sample_rate": sample_rate,
        "track_memory": bool(track_memory),
        "sample_interval_s": float(sample_interval_s),
        "seed": seed,
        "reference_audio": reference_audio,
    }
    return PerfReport(records=records, summary=summarize(records), config=config)


def long_text_memory(
    synth: Synthesizer,
    base_text: str,
    *,
    lengths: Sequence[int] = (50, 100, 200, 400, 800),
    reference_audio: str | None = None,
    seed: int | None = None,
    track_memory: bool = True,
    device: str = "auto",
    sample_interval_s: float = 0.01,
    warmup: int = 0,
) -> list[PerfRecord]:
    """Measure peak memory and RTF while the input grows to each of ``lengths`` characters.

    The text for length ``n`` is ``base_text`` repeated and cut to exactly ``n`` characters.
    """
    base = base_text.strip()
    if not base:
        raise ValueError("base_text must not be empty")
    texts = [(base * (n // len(base) + 1))[:n] for n in lengths]
    report = measure(
        synth,
        texts,
        warmup=warmup,
        repeats=1,
        reference_audio=reference_audio,
        seed=seed,
        track_memory=track_memory,
        device=device,
        sample_interval_s=sample_interval_s,
    )
    return report.records
