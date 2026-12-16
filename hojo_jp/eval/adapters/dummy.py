"""Deterministic fake synthesizer for tests and pipeline checks (no model, numpy only).

The output is a sine tone whose length is proportional to the number of non-whitespace
characters. With ``streaming=True`` the same waveform is yielded in ``chunk_s`` pieces,
optionally with artificial delays so latency measurements can be exercised.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass
class DummySynthesizer:
    sample_rate: int = 24000
    seconds_per_char: float = 0.15
    frequency: float = 220.0
    amplitude: float = 0.3
    streaming: bool = False
    chunk_s: float = 0.08
    first_chunk_delay_s: float = 0.0
    chunk_delay_s: float = 0.0
    fail_on: str | None = None
    device: str = "cpu"

    def waveform(self, text: str) -> np.ndarray:
        n_chars = sum(1 for ch in text if not ch.isspace())
        n = int(round(n_chars * self.seconds_per_char * self.sample_rate))
        t = np.arange(n, dtype=np.float64) / float(self.sample_rate)
        return (self.amplitude * np.sin(2.0 * np.pi * self.frequency * t)).astype(np.float32)

    def __call__(
        self,
        text: str,
        *,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray | Iterator[np.ndarray]:
        if self.fail_on is not None and self.fail_on in text:
            raise RuntimeError(f"dummy synthesizer failure for {text!r}")
        wav = self.waveform(text)
        if not self.streaming:
            if self.first_chunk_delay_s:
                time.sleep(self.first_chunk_delay_s)
            return wav
        return self._stream(wav)

    def _stream(self, wav: np.ndarray) -> Iterator[np.ndarray]:
        step = max(1, int(round(self.chunk_s * self.sample_rate)))
        for i, start in enumerate(range(0, len(wav), step)):
            delay = self.first_chunk_delay_s if i == 0 else self.chunk_delay_s
            if delay:
                time.sleep(delay)
            yield wav[start : start + step]


def create(
    sample_rate: int = 24000,
    seconds_per_char: float = 0.15,
    frequency: float = 220.0,
    amplitude: float = 0.3,
    streaming: bool = False,
    chunk_s: float = 0.08,
    first_chunk_delay_s: float = 0.0,
    chunk_delay_s: float = 0.0,
    fail_on: str | None = None,
) -> DummySynthesizer:
    """Factory for :data:`hojo_jp.eval.synth.SHORTCUTS` ``"dummy"``."""
    return DummySynthesizer(
        sample_rate=int(sample_rate),
        seconds_per_char=float(seconds_per_char),
        frequency=float(frequency),
        amplitude=float(amplitude),
        streaming=bool(streaming),
        chunk_s=float(chunk_s),
        first_chunk_delay_s=float(first_chunk_delay_s),
        chunk_delay_s=float(chunk_delay_s),
        fail_on=fail_on,
    )
