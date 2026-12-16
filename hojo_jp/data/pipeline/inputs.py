"""Input adapters: turn the ``source`` config section into an iterable of raw utterances.

The dataset loaders themselves live in ``hojo_jp.data.sources`` (another workstream). The
pipeline only relies on the ``RawUtterance`` shape and on the ``Source`` protocol:
``kind: source`` with ``target: "hojo_jp.data.sources.gol:GolSource"``, ``kwargs`` and
optional ``shards`` / ``limit_per_shard`` iterates an adapter shard by shard;
``kind: python`` with ``target: "module:callable"`` takes any iterable factory.
Two small built-in kinds exist for local checks: ``audio_dir`` and ``synthetic``.

Conventions a source should follow (see docs/datasets/pipeline.md):

* ``source`` + ``":"`` + ``utt_id`` must reproduce the CuteTTS-jp ``utterance_id``
  (``gol:<game_id>:<file>.wav``, ``moe:<speaker>:<stem>``), or ``meta["utterance_id"]``
  must hold it.
* ``meta["source_shard"]`` names the input shard (tar / zip / parquet file) the utterance
  came from; the manifest lists these for the dataset version.
* ``meta["audio_ref"]`` locates the original audio (``<archive>::<member>``).
* The iteration order must be deterministic (resume relies on it).
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["SimpleUtterance", "iter_source"]


@dataclass
class SimpleUtterance:
    """Same fields as ``hojo_jp.data.sources.base.RawUtterance``."""

    source: str
    utt_id: str
    speaker_key: str
    audio: np.ndarray
    sample_rate: int
    text: str
    text_source: str = "script"
    meta: dict[str, Any] = field(default_factory=dict)


def _import(target: str) -> Any:
    module, _, attr = target.partition(":")
    if not module or not attr:
        raise ValueError(f"target must look like 'package.module:callable', got {target!r}")
    obj: Any = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _audio_dir(cfg: Mapping[str, Any]) -> Iterator[SimpleUtterance]:
    """Audio files under ``root``; text/speaker from an optional ``transcripts`` JSONL.

    JSONL rows: ``{"path": <relative path>, "text": ..., "speaker": ...}``. Without a row
    the text is empty and the speaker is the parent directory name.
    """
    import soundfile as sf

    root = Path(cfg["root"]).expanduser()
    name = str(cfg.get("name", "local"))
    rows: dict[str, dict[str, Any]] = {}
    if cfg.get("transcripts"):
        with Path(cfg["transcripts"]).expanduser().open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    rows[str(row["path"])] = row
    patterns = cfg.get("patterns", ["**/*.wav", "**/*.flac"])
    files = sorted({p for pat in patterns for p in root.glob(pat) if p.is_file()})
    for path in files:
        rel = path.relative_to(root).as_posix()
        row = rows.get(rel, {})
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        yield SimpleUtterance(
            source=name,
            utt_id=str(row.get("utt_id", rel)),
            speaker_key=str(row.get("speaker", path.parent.name)),
            audio=audio.mean(axis=1).astype(np.float32),
            sample_rate=int(sr),
            text=str(row.get("text", "")),
            text_source=str(row.get("text_source", "script")),
            meta={"audio_ref": str(path), "source_shard": str(cfg.get("shard_name", root.name))},
        )


def _synthetic(cfg: Mapping[str, Any]) -> Iterator[SimpleUtterance]:
    """Deterministic harmonic tones with silent padding (benchmarks and tests)."""
    n = int(cfg.get("count", 10))
    sr = int(cfg.get("sample_rate", 48000))
    seconds = float(cfg.get("seconds", 3.0))
    per_shard = int(cfg.get("per_source_shard", 100))
    for i in range(n):
        rng = np.random.default_rng(i)
        f0 = 100.0 + 150.0 * (i % 4) / 3
        t = np.arange(int(sr * seconds)) / sr
        voice = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
        env = 0.5 - 0.5 * np.cos(2 * np.pi * np.minimum(t / seconds, 1.0))
        x = 0.2 * voice * env + 1e-3 * rng.standard_normal(len(t))
        pad = np.zeros(int(0.3 * sr))
        audio = np.concatenate([pad, x, pad]).astype(np.float32)
        yield SimpleUtterance(
            source="synthetic",
            utt_id=f"s{i // per_shard:03d}:{i:06d}.wav",
            speaker_key=f"spk{i % 4}",
            audio=audio,
            sample_rate=sr,
            text=str(cfg.get("text", "こんにちは、今日はいい天気ですね。")),
            meta={"source_shard": f"synthetic-{i // per_shard:03d}", "audio_ref": f"synthetic:{i}"},
        )


def _source_object(cfg: Mapping[str, Any]) -> Iterator[Any]:
    """A ``hojo_jp.data.sources`` adapter (``list_shards`` / ``iter_utterances(shard=...)``).

    Shards are visited in the configured order (``shards``) or in ``list_shards()`` order;
    ``meta["source_shard"]`` is set to the shard name when the adapter does not set it.
    """
    obj = _import(str(cfg["target"]))(**dict(cfg.get("kwargs") or {}))
    shards = list(cfg.get("shards") or obj.list_shards())
    limit = cfg.get("limit_per_shard")
    for shard in shards:
        for utt in obj.iter_utterances(shard=shard, limit=limit):
            utt.meta.setdefault("source_shard", str(shard))
            yield utt


def iter_source(cfg: Mapping[str, Any]) -> Iterable[Any]:
    """Build the raw-utterance iterable described by the ``source`` config section."""
    kind = cfg.get("kind")
    if kind == "python":
        factory = _import(str(cfg["target"]))
        result = factory(**dict(cfg.get("kwargs") or {}))
        return result
    if kind == "source":
        return _source_object(cfg)
    if kind == "audio_dir":
        return _audio_dir(cfg)
    if kind == "synthetic":
        return _synthetic(cfg)
    raise ValueError(f"unknown source kind {kind!r} (source | python | audio_dir | synthetic)")
