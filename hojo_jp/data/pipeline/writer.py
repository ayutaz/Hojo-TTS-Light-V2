"""Shard writer: latent / speaker stores, metadata files, completion markers, manifest.

Output layout (``out_dir``)::

    manifest.json                   dataset version, config hash, code commit, sources, totals
    latents/meta.json               CuteTTS-jp ``shard-v1`` store of VAE mu [T, 64] (float16)
    latents/shard-00000.bin|.idx
    speaker/meta.json               CuteTTS-jp ``shard-v1`` store of ECAPA [1, 256] (float16)
    speaker/shard-00000.bin|.idx
    manifest/shard-00000.jsonl      accepted utterances (CuteTTS-jp ``Utterance`` fields + extras)
    text/shard-00000.jsonl          reading and Mecari analysis JSON (ja), or text_rendered +
                                    frontend_id (en / zh), keyed by utterance_id
    records/shard-00000.jsonl       every input with its decisions (accepted or not)
    shards/shard-00000.done.json    completion marker + per-shard statistics

The ``latents``/``speaker`` directories follow ``cutetts.training.latents`` (CuteTTS-jp,
Apache-2.0, Copyright ayutaz) byte for byte: ``.bin`` is header-less little-endian float16
rows concatenated, ``.idx`` is ``"<utterance_id>\\t<byte offset>\\t<rows>\\n"`` and
``meta.json`` carries ``cache_format: "shard-v1"``, so ``LatentCacheReader`` /
``SpeakerEmbeddingCacheReader`` of CuteTTS-jp can read them directly.

One work shard (``shard_size`` inputs) maps to one ``.bin`` per store. A shard is first
written to ``*.tmp`` files, renamed into place, and only then marked done. Resuming skips
shards with a done marker and rewrites any other shard from scratch.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from hojo_jp.data.pipeline.types import Item

__all__ = [
    "CACHE_FORMAT_VERSION",
    "DatasetWriter",
    "ShardStoreReader",
    "audio_sha256",
    "dataset_version",
    "read_jsonl",
    "audio_ref_of",
    "source_shard_of",
    "utterance_id_of",
]

CACHE_FORMAT_VERSION = "shard-v1"
LATENT_DIM = 64
SPEAKER_DIM = 256
_DTYPES = {"float16": np.float16, "float32": np.float32}


ID_STYLES = ("source", "cutetts")


def utterance_id_of(item: Item, style: str = "source") -> str:
    """Record id shared by every file.

    1. ``meta["utterance_id"]`` when the source provides one;
    2. ``style="cutetts"`` and source ``gol``: ``gol:<game_id>:<basename>`` (the
       CuteTTS-jp ``manifests-v2`` id; ``hojo_jp.data.sources.gol`` uses
       ``gol:<game>:<speaker_hash>/<FilePath>``, i.e. with the speaker directory);
    3. ``utt_id`` itself when it already starts with ``"<source>:"``;
    4. otherwise ``"<source>:<utt_id>"``.
    """
    if style not in ID_STYLES:
        raise ValueError(f"id style must be one of {ID_STYLES}, got {style!r}")
    explicit = item.meta.get("utterance_id")
    if explicit:
        key = str(explicit)
    elif style == "cutetts" and item.source == "gol" and item.meta.get("game_id"):
        member = str(item.meta.get("file_path") or item.utt_id.rsplit(":", 1)[-1])
        key = f"gol:{item.meta['game_id']}:{PurePosixPath(member).name}"
    elif item.utt_id.startswith(f"{item.source}:"):
        key = item.utt_id
    else:
        key = item.key
    if not key or any(ch in key for ch in ("\t", "\n", "\r")):
        raise ValueError(f"invalid utterance id {key!r}")
    return key


def source_shard_of(item: Item) -> str | None:
    """Input shard name: ``meta["source_shard"]``, else ``meta["tar"]`` / ``meta["shard"]``."""
    for key in ("source_shard", "tar", "shard"):
        value = item.meta.get(key)
        if value is not None:
            return str(value)
    return None


def audio_ref_of(item: Item) -> str:
    """``meta["audio_ref"]``, else ``"<tar>::<member>"`` built from gol-style meta."""
    if item.meta.get("audio_ref"):
        return str(item.meta["audio_ref"])
    tar, path = item.meta.get("tar"), item.meta.get("file_path")
    if tar and path:
        speaker = item.meta.get("speaker_hash")
        member = f"{speaker}/{path}" if speaker else str(path)
        return f"{tar}::{member}"
    return ""


def audio_sha256(audio: np.ndarray) -> str:
    """sha256 of the waveform as 16-bit PCM (what is hashed for exact-duplicate detection)."""
    pcm = np.clip(np.round(np.asarray(audio, dtype=np.float64) * 32767.0), -32768, 32767)
    return hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()


def _item_sha256(item: Item) -> str:
    return item.audio_sha256 if item.audio_sha256 is not None else audio_sha256(item.audio)


def dataset_version(config_sha256: str, code_commit: str, source_shards: Iterable[str]) -> str:
    """Short id from the config hash, the code commit and the sorted list of source shards."""
    payload = json.dumps(
        {"config": config_sha256, "code": code_commit, "sources": sorted(set(source_shards))},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=_json_default, allow_nan=False)


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _fsync_write(path: Path, data: bytes) -> None:
    with path.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


class ShardStoreReader:
    """Minimal reader of a ``shard-v1`` store (dict index; fine up to a few million rows)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.meta: dict[str, Any] = json.loads((self.root / "meta.json").read_text("utf-8"))
        if self.meta.get("cache_format") != CACHE_FORMAT_VERSION:
            raise ValueError(f"{root}: unsupported cache_format {self.meta.get('cache_format')!r}")
        self.row_dim = int(self.meta["row_dim"])
        self.dtype = np.dtype(_DTYPES[self.meta["dtype"]])
        self._index: dict[str, tuple[int, int, int]] = {}
        for idx in sorted(self.root.glob("shard-*.idx")):
            shard = int(idx.name[len("shard-") : -len(".idx")])
            with idx.open("r", encoding="utf-8", newline="\n") as fh:
                for line in fh:
                    if not line.endswith("\n"):
                        break
                    key, off, rows = line[:-1].split("\t")
                    self._index[key] = (shard, int(off), int(rows))

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, key: object) -> bool:
        return key in self._index

    def keys(self) -> list[str]:
        return list(self._index)

    def read(self, key: str) -> np.ndarray:
        shard, off, rows = self._index[key]
        path = self.root / f"shard-{shard:05d}.bin"
        count = rows * self.row_dim
        with path.open("rb") as fh:
            fh.seek(off)
            flat = np.frombuffer(fh.read(count * self.dtype.itemsize), dtype=self.dtype)
        return flat.reshape(rows, self.row_dim).astype(np.float32)


class _StoreDir:
    def __init__(self, root: Path, meta: dict[str, Any]) -> None:
        self.root = root
        self.meta = meta
        self.dtype = np.dtype(_DTYPES[meta["dtype"]])
        self.row_dim = int(meta["row_dim"])
        root.mkdir(parents=True, exist_ok=True)
        meta_path = root / "meta.json"
        if meta_path.is_file():
            existing = json.loads(meta_path.read_text("utf-8"))
            diff = {k: (existing.get(k), v) for k, v in meta.items() if existing.get(k) != v}
            if diff:
                raise ValueError(f"{root} was written with different settings: {diff}")
        else:
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", "utf-8")

    def paths(self, shard: int) -> tuple[Path, Path]:
        stem = self.root / f"shard-{shard:05d}"
        return stem.with_suffix(".bin"), stem.with_suffix(".idx")

    def encode(self, rows: Sequence[tuple[str, np.ndarray]]) -> tuple[bytes, bytes]:
        blobs: list[bytes] = []
        index: list[str] = []
        offset = 0
        for key, value in rows:
            arr = np.asarray(value, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[1] != self.row_dim or arr.shape[0] < 1:
                raise ValueError(f"{key}: expected [rows, {self.row_dim}], got {arr.shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"{key}: record contains NaN/Inf")
            data = np.ascontiguousarray(arr, dtype=self.dtype.newbyteorder("<")).tobytes()
            blobs.append(data)
            index.append(f"{key}\t{offset}\t{arr.shape[0]}\n")
            offset += len(data)
        return b"".join(blobs), "".join(index).encode("utf-8")


class DatasetWriter:
    """Writes one work shard at a time; see the module docstring for the layout."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        latent_meta: Mapping[str, Any],
        speaker_meta: Mapping[str, Any],
        latent_dtype: str = "float16",
        speaker_dtype: str = "float16",
        id_style: str = "source",
    ) -> None:
        if id_style not in ID_STYLES:
            raise ValueError(f"id_style must be one of {ID_STYLES}, got {id_style!r}")
        self.id_style = id_style
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # Same keys as CuteTTS-jp CacheMeta / SpeakerCacheMeta + store payload.
        lat = {
            "vae_checkpoint_sha256": str(latent_meta["vae_checkpoint_sha256"]),
            "preprocessing_version": str(latent_meta["preprocessing_version"]),
            "sample_rate": int(latent_meta.get("sample_rate", 24000)),
            "latent_dim": LATENT_DIM,
            "dtype": latent_dtype,
            "cache_format": CACHE_FORMAT_VERSION,
            "record_kind": "acoustic_latent",
            "row_dim": LATENT_DIM,
            "frame_rate": float(latent_meta.get("frame_rate", 12.5)),
        }
        spk = {
            "speaker_encoder_sha256": str(speaker_meta["speaker_encoder_sha256"]),
            "preprocessing_version": str(speaker_meta["preprocessing_version"]),
            "sample_rate": int(speaker_meta.get("sample_rate", 16000)),
            "embedding_dim": SPEAKER_DIM,
            "dtype": speaker_dtype,
            "cache_format": CACHE_FORMAT_VERSION,
            "record_kind": "speaker_embedding",
            "row_dim": SPEAKER_DIM,
        }
        self.latents = _StoreDir(self.out_dir / "latents", lat)
        self.speaker = _StoreDir(self.out_dir / "speaker", spk)
        for sub in ("manifest", "text", "records", "shards"):
            (self.out_dir / sub).mkdir(exist_ok=True)

    # -- markers ---------------------------------------------------------------

    def _marker(self, shard: int) -> Path:
        return self.out_dir / "shards" / f"shard-{shard:05d}.done.json"

    def is_done(self, shard: int) -> bool:
        return self._marker(shard).is_file()

    def done_shards(self) -> list[int]:
        out = []
        for p in (self.out_dir / "shards").glob("shard-*.done.json"):
            out.append(int(p.name[len("shard-") : len("shard-") + 5]))
        return sorted(out)

    def shard_stats(self) -> list[dict[str, Any]]:
        return [json.loads(self._marker(s).read_text("utf-8")) for s in self.done_shards()]

    def _shard_files(self, shard: int) -> list[Path]:
        name = f"shard-{shard:05d}"
        return [
            *self.latents.paths(shard),
            *self.speaker.paths(shard),
            self.out_dir / "manifest" / f"{name}.jsonl",
            self.out_dir / "text" / f"{name}.jsonl",
            self.out_dir / "records" / f"{name}.jsonl",
        ]

    # -- rows --------------------------------------------------------------------

    @staticmethod
    def _manifest_row(item: Item, uid: str, shard: int, sha: str) -> dict[str, Any]:
        row: dict[str, Any] = {
            "utterance_id": uid,
            "dataset_id": item.source,
            "audio_ref": audio_ref_of(item),
            "text_raw": item.text,
            "speaker_id": item.speaker_key,
            "duration": item.duration,
            "sample_rate": item.orig_sample_rate,
            "language": str(item.meta.get("language", "ja")),
        }
        for opt in ("game_id", "text_normalized", "quality_score"):
            if item.meta.get(opt) is not None:
                row[opt] = item.meta[opt]
        if item.reading is not None:
            row["reading"] = item.reading
        if item.text_rendered is not None:  # en / zh: no Mecari; used as is by training
            row["text_rendered"] = item.text_rendered
            row["frontend_id"] = item.frontend_id
        row.update(
            {
                "text_source": item.text_source,
                "orig_duration": item.orig_duration,
                "latent_frames": None if item.latent is None else int(item.latent.shape[0]),
                "audio_sha256": sha,
                "asr_text": item.asr_text,
                "metrics": {k: _finite_or_none(v) for k, v in item.metrics.items()},
                "shard": shard,
                "source_shard": source_shard_of(item),
                "source_utt_id": item.utt_id,
                "is_generic_speaker": bool(item.meta.get("is_generic_speaker", False)),
            }
        )
        return row

    @staticmethod
    def _record_row(item: Item, uid: str) -> dict[str, Any]:
        rej = item.rejection
        return {
            "utterance_id": uid,
            "speaker_id": item.speaker_key,
            "accepted": rej is None,
            "rejected_stage": None if rej is None else rej.stage,
            "reason": None if rej is None else rej.reason,
            "orig_duration": item.orig_duration,
            "duration": item.duration,
            "decisions": [d.to_json() for d in item.decisions],
            "metrics": {k: _finite_or_none(v) for k, v in item.metrics.items()},
        }

    # -- shard -------------------------------------------------------------------

    def write_shard(
        self,
        shard: int,
        items: Sequence[Item],
        *,
        timings: Mapping[str, float],
        wall_sec: float,
        extra_stats: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.is_done(shard):
            raise FileExistsError(f"shard {shard} is already complete")
        t_write = time.perf_counter()
        targets = self._shard_files(shard)
        for path in targets:  # stale output of an interrupted run
            for stale in (path, path.with_name(path.name + ".tmp")):
                stale.unlink(missing_ok=True)

        lat_rows: list[tuple[str, np.ndarray]] = []
        spk_rows: list[tuple[str, np.ndarray]] = []
        manifest_lines: list[str] = []
        text_lines: list[str] = []
        record_lines: list[str] = []
        rejected: dict[str, dict[str, int]] = {}
        rejected_sec: dict[str, float] = {}
        source_shards: set[str] = set()
        n_acc = 0
        in_sec = acc_sec = 0.0
        seen: set[str] = set()
        for item in items:
            uid = utterance_id_of(item, self.id_style)
            if uid in seen:
                raise ValueError(f"duplicate utterance id within shard {shard}: {uid}")
            seen.add(uid)
            in_sec += item.orig_duration
            src_shard = source_shard_of(item)
            if src_shard is not None:
                source_shards.add(src_shard)
            record_lines.append(_dumps(self._record_row(item, uid)))
            rej = item.rejection
            if rej is not None:
                rejected.setdefault(rej.stage, {}).setdefault(rej.reason, 0)
                rejected[rej.stage][rej.reason] += 1
                rejected_sec[rej.stage] = rejected_sec.get(rej.stage, 0.0) + item.orig_duration
                continue
            n_acc += 1
            acc_sec += item.duration
            sha = _item_sha256(item)
            manifest_lines.append(_dumps(self._manifest_row(item, uid, shard, sha)))
            if item.reading is not None or item.text_analysis is not None:
                text_lines.append(
                    _dumps(
                        {
                            "utterance_id": uid,
                            "text_raw": item.text,
                            "reading": item.reading,
                            "analysis": item.text_analysis,
                        }
                    )
                )
            elif item.text_rendered is not None:
                text_lines.append(
                    _dumps(
                        {
                            "utterance_id": uid,
                            "text_raw": item.text,
                            "language": str(item.meta.get("language", "")),
                            "text_rendered": item.text_rendered,
                            "frontend_id": item.frontend_id,
                        }
                    )
                )
            if item.latent is not None:
                lat_rows.append((uid, item.latent))
            if item.speaker_embedding is not None:
                spk_rows.append((uid, item.speaker_embedding))

        lat_bin, lat_idx = self.latents.encode(lat_rows)
        spk_bin, spk_idx = self.speaker.encode(spk_rows)

        def text(lines: list[str]) -> bytes:
            return "".join(line + "\n" for line in lines).encode("utf-8")

        payloads = [
            lat_bin,
            lat_idx,
            spk_bin,
            spk_idx,
            text(manifest_lines),
            text(text_lines),
            text(record_lines),
        ]
        for path, data in zip(targets, payloads, strict=True):
            _fsync_write(path.with_name(path.name + ".tmp"), data)
        for path in targets:
            os.replace(path.with_name(path.name + ".tmp"), path)

        stats: dict[str, Any] = {
            "shard": shard,
            "n_input": len(items),
            "n_accepted": n_acc,
            "input_sec": in_sec,
            "accepted_sec": acc_sec,
            "rejected": rejected,
            "rejected_sec": rejected_sec,
            "stage_seconds": {**dict(timings), "write": time.perf_counter() - t_write},
            "wall_sec": wall_sec + (time.perf_counter() - t_write),
            "source_shards": sorted(source_shards),
            "latent_bytes": len(lat_bin),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if extra_stats:
            stats.update(extra_stats)
        marker = self._marker(shard)
        tmp = marker.with_name(marker.name + ".tmp")
        _fsync_write(tmp, (json.dumps(stats, ensure_ascii=False, indent=2) + "\n").encode())
        os.replace(tmp, marker)
        return stats

    # -- dataset manifest ----------------------------------------------------------

    def write_manifest(
        self,
        *,
        config: Mapping[str, Any],
        config_sha256: str,
        code: Mapping[str, Any],
        provenance: Mapping[str, Any],
    ) -> dict[str, Any]:
        stats = self.shard_stats()
        source_shards = sorted({s for st in stats for s in st.get("source_shards", [])})
        totals: dict[str, Any] = {
            "n_input": 0,
            "n_accepted": 0,
            "input_sec": 0.0,
            "accepted_sec": 0.0,
            "wall_sec": 0.0,
            "stage_seconds": {},
            "rejected": {},
        }
        for st in stats:
            for key in ("n_input", "n_accepted", "input_sec", "accepted_sec", "wall_sec"):
                totals[key] += st[key]
            for k, v in st.get("stage_seconds", {}).items():
                totals["stage_seconds"][k] = totals["stage_seconds"].get(k, 0.0) + v
            for stage, reasons in st.get("rejected", {}).items():
                bucket = totals["rejected"].setdefault(stage, {})
                for reason, n in reasons.items():
                    bucket[reason] = bucket.get(reason, 0) + n
        manifest = {
            "format": "hojo-jp-preprocessed-v1",
            "dataset_version": dataset_version(
                config_sha256, str(code.get("commit")), source_shards
            ),
            "config_sha256": config_sha256,
            "code": dict(code),
            "config": dict(config),
            "provenance": dict(provenance),
            "shards": [st["shard"] for st in stats],
            "source_shards": source_shards,
            "totals": totals,
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        path = self.out_dir / "manifest.json"
        tmp = path.with_name("manifest.json.tmp")
        tmp.write_text(_dumps(manifest) + "\n", "utf-8")
        os.replace(tmp, path)
        return json.loads(path.read_text("utf-8"))
