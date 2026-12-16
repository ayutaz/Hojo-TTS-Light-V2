"""Decode audio bytes (WAV / FLAC / MP3 / OGG via libsndfile) to float32 mono."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from hojo_jp.data.sources.base import SourceError


def decode_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Decode an encoded audio file to ``(float32 mono waveform, sample_rate)``.

    Multi-channel audio is averaged to mono. Integer PCM (16/24/32 bit) is scaled to
    [-1, 1] by libsndfile. No resampling is done.
    """
    try:
        wave, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as error:  # soundfile raises several error types
        raise SourceError(f"cannot decode audio ({len(data)} bytes): {error}") from error
    mono = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float32), int(rate)


def audio_info(data: bytes) -> tuple[int, float]:
    """Return ``(sample_rate, duration_seconds)`` without decoding the samples."""
    try:
        info = sf.info(io.BytesIO(data))
    except Exception as error:
        raise SourceError(f"cannot read audio header: {error}") from error
    return int(info.samplerate), float(info.duration)
