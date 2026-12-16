"""Audio I/O helpers shared by every metric (mono float32, optional resampling)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def to_mono(wav: np.ndarray) -> np.ndarray:
    """(n,) or (n, ch) / (ch, n) -> (n,) float32."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {arr.shape}")
    # soundfile gives (frames, channels); torch-style is (channels, frames).
    axis = 1 if arr.shape[0] >= arr.shape[1] else 0
    return np.asarray(arr.mean(axis=axis), dtype=np.float32)


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Band-limited resampling via torchaudio (a core dependency)."""
    if orig_sr == target_sr or wav.size == 0:
        return np.asarray(wav, dtype=np.float32)
    import torch
    import torchaudio.functional as F

    tensor = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    out = F.resample(tensor, orig_sr, target_sr)
    return np.asarray(out.numpy(), dtype=np.float32)


def load_audio(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Read any soundfile-supported file as mono float32, optionally resampled."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = to_mono(data)
    if target_sr is not None and target_sr != sr:
        return resample(wav, int(sr), target_sr), target_sr
    return wav, int(sr)


def save_audio(path: str | Path, wav: np.ndarray, sample_rate: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), to_mono(wav), sample_rate)


def duration_s(wav: np.ndarray, sample_rate: int) -> float:
    return float(len(wav)) / float(sample_rate) if sample_rate > 0 else 0.0
