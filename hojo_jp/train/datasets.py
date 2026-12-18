"""Precomputed-latent dataset for OnlineWavTtsModel training (shard-v1 + manifest).

Inputs (``docs/datasets/pipeline.md``):

* ``latents/``: shard-v1 store of VAE posterior mu ``[T, 64]`` (before latent
  normalisation; ``.bin`` = headerless little-endian float16, ``.idx`` = ``id\\toffset\\trows``,
  ``meta.json`` with ``vae_checkpoint_sha256``). Loading stops if the sha256 differs from
  the Hojo VAE (ADR-001: CuteTTS latents are a different VAE).
* ``speaker/``: shard-v1 store of L2-normalised ECAPA embeddings ``[1, 256]``, or a
  directory of ``<utterance_id>.npy``.
* manifest rows: either the pipeline output directory (``manifest/*.jsonl`` joined with
  ``text/*.jsonl`` and ``splits/assignments.jsonl`` by ``utterance_id``), or one JSONL file
  with ``utterance_id`` (or ``utt_id``), ``speaker_id``, ``voice_cluster_id``, ``split`` and
  either ``analysis`` (Mecari ``Analysis`` dict) or a pre-rendered ``text_rendered`` +
  ``frontend_id`` (path for machines without Mecari; rendering an ``analysis`` itself
  needs no Mecari).

Per example: text = ``render_tagged(analysis, style)`` (frontend id goes to
``batch["meta"]["frontend_id"]``); target latents + ``pad_silence_frames`` frames of the
VAE's silence mu (stop label lands after the silence); reference = another utterance of
the same ``voice_cluster_id``, re-drawn every epoch from (seed, epoch, index) so it is
reproducible on resume and never fixed to one pair (CuteTTS-jp R-012); speaker embedding of
the reference (as the official ``_compile_batch``). Utterances longer than
``max_target_frames`` are excluded (never cut); the reference is shortened to fit
``max_seq_len``.

Mixing (``source_weights``, optional): one merged ``data_dir`` whose rows carry a source
name (``source_key``, default ``source``). Every epoch draws ``samples_per_epoch`` indices
(default: the number of kept utterances) so that each source's share equals its normalised
weight (:class:`SourceMixer`). A source drawn more often than it has utterances repeats all
of them and draws the remainder without replacement; a source drawn less often gets a
random subset without replacement. The draw is a pure function of (seed, epoch), and the
length-bucketed sampler orders that multiset as before, so resume and rank sharding are
unchanged. Without ``source_weights`` the behaviour is exactly the unmixed one.

``source_weight_unit``: ``utterances`` (default; the weight is the share of drawn
utterances) or ``hours`` (the weight is the share of drawn *audio*: each source's draw
count is divided by its mean length, so a source of short clips is not under-represented
in time). Replay of English / Chinese (``docs/datasets/replay-en-zh.md``) mixes by
language: ``source_key: language`` and ``source_weights: {ja: 0.85, en: 0.075, zh: 0.075}``
with ``source_weight_unit: hours``.

Languages: Japanese rows are rendered from their Mecari ``analysis``; English / Chinese
rows (``language`` not ``ja``) carry ``text_rendered`` + ``frontend_id``
(``upstream-raw-<lang>-r1``, the raw text as the upstream inference tokenizes it) and use
them even if an ``analysis`` slipped in. The frontend ids are checked per language.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from hojo_jp.train.data import TrainData
from hojo_jp.train.packing import (
    PromptSpec,
    collate_packed,
    pack_example,
    prompt_spec_from_tokenizer,
    text_segment_ids,
)

LATENT_DIM = 64
SPEAKER_DIM = 256
_NP_DTYPES = {"float16": "<f2", "fp16": "<f2", "float32": "<f4", "fp32": "<f4"}


class VaeMismatchError(ValueError):
    """The latents were not produced by the Hojo AudioVAE this model uses."""


# --------------------------------------------------------------------------- shard-v1


class ShardStore:
    """Read-only shard-v1 store (memory-mapped ``.bin`` files)."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        meta_path = self.root / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"{meta_path} not found (not a shard-v1 store)")
        self.meta: dict[str, Any] = json.loads(meta_path.read_text("utf-8"))
        fmt = self.meta.get("cache_format", "shard-v1")
        if fmt != "shard-v1":
            raise ValueError(f"{self.root}: unsupported cache_format {fmt!r}")
        self.row_dim = int(
            self.meta.get("row_dim")
            or self.meta.get("latent_dim")
            or self.meta.get("embedding_dim")
            or 0
        )
        if self.row_dim <= 0:
            raise ValueError(f"{meta_path}: row_dim missing")
        self.dtype = np.dtype(_NP_DTYPES[str(self.meta.get("dtype", "float16"))])
        self.index: dict[str, tuple[int, int, int]] = {}
        for idx in sorted(self.root.glob("shard-*.idx")):
            shard = int(idx.name[len("shard-") : -len(".idx")])
            with idx.open("r", encoding="utf-8", newline="\n") as fh:
                for line in fh:
                    if not line.endswith("\n"):
                        break  # partially written line
                    key, off, rows = line[:-1].split("\t")
                    self.index[key] = (shard, int(off), int(rows))
        self._maps: dict[int, np.memmap] = {}

    def __contains__(self, key: object) -> bool:
        return key in self.index

    def __len__(self) -> int:
        return len(self.index)

    def rows(self, key: str) -> int:
        return self.index[key][2]

    def read(self, key: str) -> np.ndarray:
        shard, off, rows = self.index[key]
        mm = self._maps.get(shard)
        if mm is None:
            mm = np.memmap(self.root / f"shard-{shard:05d}.bin", dtype=self.dtype, mode="r")
            self._maps[shard] = mm
        start = off // self.dtype.itemsize
        flat = mm[start : start + rows * self.row_dim]
        return np.asarray(flat, dtype=np.float32).reshape(rows, self.row_dim)

    def __getstate__(self) -> dict[str, Any]:  # memmaps are reopened in workers
        state = dict(self.__dict__)
        state["_maps"] = {}
        return state


class NpyStore:
    """``<dir>/<id>.npy`` fallback for speaker embeddings (``:`` / ``/`` -> ``_``)."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    @staticmethod
    def _name(key: str) -> str:
        return key.replace("/", "_").replace(":", "_") + ".npy"

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (self.root / self._name(key)).is_file()

    def read(self, key: str) -> np.ndarray:
        return np.load(self.root / self._name(key)).astype(np.float32).reshape(1, -1)


def open_speaker_store(root: str | os.PathLike[str]) -> ShardStore | NpyStore:
    return ShardStore(root) if (Path(root) / "meta.json").is_file() else NpyStore(root)


def check_vae_sha256(meta: Mapping[str, Any], expected: str, where: str = "") -> None:
    got = meta.get("vae_checkpoint_sha256")
    if not got:
        raise VaeMismatchError(f"{where}: meta.json has no vae_checkpoint_sha256")
    if str(got).lower() != expected.lower():
        raise VaeMismatchError(
            f"{where}: latents were made with VAE {got}, but the model uses {expected}. "
            "Re-encode with the Hojo AudioVAE (ADR-001)."
        )


# --------------------------------------------------------------------------- manifest


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _uid(row: Mapping[str, Any]) -> str:
    uid = row.get("utterance_id", row.get("utt_id"))
    if uid is None:
        raise KeyError("manifest row has no utterance_id / utt_id")
    return str(uid)


def load_pipeline_rows(data_dir: Path) -> list[dict[str, Any]]:
    """Join ``manifest/``, ``text/`` and ``splits/assignments.jsonl`` of a pipeline output."""
    done = {p.name.split(".")[0] for p in (data_dir / "shards").glob("shard-*.done.json")}
    manifests = sorted((data_dir / "manifest").glob("shard-*.jsonl"))
    if done:
        manifests = [p for p in manifests if p.stem in done]
    if not manifests:
        raise FileNotFoundError(f"no finished manifest shards under {data_dir}/manifest")
    text: dict[str, dict[str, Any]] = {}
    for p in sorted((data_dir / "text").glob("shard-*.jsonl")):
        if done and p.stem not in done:
            continue
        for r in _read_jsonl(p):
            text[_uid(r)] = r
    assign_path = data_dir / "splits" / "assignments.jsonl"
    assign = {_uid(r): r for r in _read_jsonl(assign_path)} if assign_path.is_file() else {}
    if not assign:
        logger.warning("{} missing: run the pipeline with --postprocess", assign_path)
    rows: list[dict[str, Any]] = []
    for p in manifests:
        for r in _read_jsonl(p):
            uid = _uid(r)
            row = dict(r)
            t = text.get(uid, {})
            if t.get("analysis") is not None:
                row["analysis"] = t["analysis"]
            if t.get("reading") is not None:
                row.setdefault("reading", t["reading"])
            if t.get("text_rendered") is not None and t.get("frontend_id"):
                row.setdefault("text_rendered", t["text_rendered"])
                row.setdefault("frontend_id", t["frontend_id"])
            a = assign.get(uid)
            if a is not None:
                row["split"] = a.get("split")
                row["voice_cluster_id"] = a.get("voice_cluster_id")
                row["excluded"] = a.get("excluded")
            rows.append(row)
    return rows


@dataclass
class Example:
    uid: str
    cluster: str
    text: str
    frontend_id: str
    frames: int  # target frames before silence padding
    source: str = ""


@dataclass
class DatasetStats:
    total: int = 0
    kept: int = 0
    excluded: Counter[str] = field(default_factory=Counter)
    frontend_ids: Counter[str] = field(default_factory=Counter)
    sources: Counter[str] = field(default_factory=Counter)  # kept utterances per source
    mixing: dict[str, Any] = field(default_factory=dict)  # SourceMixer.summary()

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "total": self.total,
            "kept": self.kept,
            "excluded": dict(self.excluded),
            "frontend_ids": dict(self.frontend_ids),
        }
        if self.mixing:
            out["mixing"] = self.mixing
        return out


def row_language(row: Mapping[str, Any]) -> str:
    """``language`` of a manifest row, lower case (missing = ``ja``)."""
    lang = row.get("language")
    return str(lang).strip().lower() if lang else "ja"


def render_row(row: Mapping[str, Any], style: str) -> tuple[str, str]:
    """(text, frontend_id) from ``analysis`` (preferred) or ``text_rendered``.

    Non-Japanese rows (en / zh replay) use ``text_rendered`` first: they must never be
    rendered through the Japanese frontend.
    """
    if row.get("text_rendered") is not None and row_language(row) != "ja":
        fid = row.get("frontend_id")
        if not fid:
            raise KeyError("text_rendered without frontend_id")
        return str(row["text_rendered"]), str(fid)
    if row.get("analysis") is not None:
        from hojo_jp.text import Analysis, render_tagged

        out = render_tagged(Analysis.from_dict(row["analysis"]), style)
        return out.text, out.frontend_id
    if row.get("text_rendered") is not None:
        fid = row.get("frontend_id")
        if not fid:
            raise KeyError("text_rendered without frontend_id")
        return str(row["text_rendered"]), str(fid)
    raise KeyError("row has neither analysis nor text_rendered")


# --------------------------------------------------------------------------- dataset


class PrecomputedTtsDataset(Dataset[dict[str, Any]]):
    """Items are packed voice-clone prompts; index with ``(index, epoch)`` (or ``index``)."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        latents: ShardStore,
        speakers: ShardStore | NpyStore,
        tokenizer: Any,
        *,
        spec: PromptSpec | None = None,
        style: str = "D",
        split: str | None = "train",
        max_seq_len: int = 2048,
        min_target_frames: int = 1,
        max_target_frames: int = 400,
        max_ref_frames: int = 250,
        min_ref_frames: int = 25,
        pad_silence_frames: int = 0,
        silence_latent: np.ndarray | None = None,
        pad_mode: str = "silence",
        ref_fallback: str = "drop",
        seed: int = 0,
        source_key: str = "source",
        exclude_sources: Sequence[str] = (),
    ) -> None:
        if pad_mode not in ("silence", "floor"):
            raise ValueError("pad_mode must be 'silence' or 'floor'")
        if ref_fallback not in ("drop", "self"):
            raise ValueError("ref_fallback must be 'drop' or 'self'")
        if pad_silence_frames > 0 and silence_latent is None:
            raise ValueError("pad_silence_frames > 0 needs silence_latent")
        self.latents = latents
        self.speakers = speakers
        self.tokenizer = tokenizer
        self.spec = spec or prompt_spec_from_tokenizer(tokenizer)
        self.style = style
        self.max_seq_len = int(max_seq_len)
        self.max_ref_frames = int(max_ref_frames)
        self.min_ref_frames = int(min_ref_frames)
        self.pad_silence_frames = int(pad_silence_frames)
        self.pad_mode = pad_mode
        self.silence = (
            None
            if silence_latent is None
            else np.asarray(silence_latent, dtype=np.float32).reshape(1, LATENT_DIM)
        )
        self.seed = int(seed)
        # Rows whose ``source`` (the dataset name, not ``source_key``) is listed here are never
        # used, whatever their split: e.g. a corpus whose terms do not allow the released model.
        self.exclude_sources = frozenset(str(s) for s in exclude_sources or ())
        self.stats = DatasetStats()

        examples: list[Example] = []
        fids_by_language: dict[str, Counter[str]] = defaultdict(Counter)
        for row in rows:
            self.stats.total += 1
            reason = self._exclusion(row, split, min_target_frames, max_target_frames)
            if reason is None:
                try:
                    text, fid = render_row(row, style)
                except Exception as exc:  # noqa: BLE001 - excluded and counted
                    reason = f"render_failed:{type(exc).__name__}"
                else:
                    if not text:
                        reason = "empty_text"
            if reason is not None:
                self.stats.excluded[reason] += 1
                continue
            uid = _uid(row)
            fids_by_language[row_language(row)][fid] += 1
            cluster = row.get("voice_cluster_id") or row.get("speaker_id") or uid
            src = row.get(source_key)
            examples.append(
                Example(
                    uid,
                    str(cluster),
                    text,
                    fid,
                    latents.rows(uid),
                    "" if src is None else str(src),
                )
            )

        members: dict[str, list[int]] = defaultdict(list)
        for i, ex in enumerate(examples):
            members[ex.cluster].append(i)
        if ref_fallback == "drop":
            alone = [i for i, ex in enumerate(examples) if len(members[ex.cluster]) < 2]
            self.stats.excluded["no_reference_partner"] += len(alone)
            keep = sorted(set(range(len(examples))) - set(alone))
            examples = [examples[i] for i in keep]
            members = defaultdict(list)
            for i, ex in enumerate(examples):
                members[ex.cluster].append(i)
        self.examples = examples
        self.members = {k: np.asarray(v, dtype=np.int64) for k, v in members.items()}
        self.stats.kept = len(examples)
        self.stats.frontend_ids.update(ex.frontend_id for ex in examples)
        self.stats.sources.update(ex.source for ex in examples)
        mixed = {k: dict(v) for k, v in fids_by_language.items() if len(v) > 1}
        if mixed:
            logger.warning("several frontend ids within one language: {}", mixed)
        logger.info("dataset: {}", self.stats.as_dict())
        if not examples:
            raise ValueError(f"dataset is empty after filtering: {self.stats.as_dict()}")

    def _exclusion(
        self, row: Mapping[str, Any], split: str | None, min_frames: int, max_frames: int
    ) -> str | None:
        uid = _uid(row)
        if self.exclude_sources and str(row.get("source")) in self.exclude_sources:
            return f"excluded_source:{row.get('source')}"
        if row.get("excluded"):
            return f"excluded:{row['excluded']}"
        if split is not None and row.get("split") != split:
            return "other_split"
        if uid not in self.latents:
            return "no_latent"
        if uid not in self.speakers:
            return "no_speaker"
        frames = self.latents.rows(uid) + self.pad_silence_frames
        if frames < min_frames:
            return "too_short"
        if frames > max_frames:
            return "too_long"
        return None

    def __len__(self) -> int:
        return len(self.examples)

    def lengths(self) -> list[int]:
        return [ex.frames + self.pad_silence_frames for ex in self.examples]

    def sources(self) -> list[str]:
        """Source name per example (``""`` when the row had no ``source_key``)."""
        return [ex.source for ex in self.examples]

    def reference_index(self, index: int, epoch: int) -> int:
        """Another utterance of the same voice cluster; a pure function of (seed, epoch, index)."""
        pool = self.members[self.examples[index].cluster]
        others = pool[pool != index]
        if others.size == 0:
            return index
        rng = np.random.default_rng([self.seed, int(epoch), int(index)])
        return int(others[int(rng.integers(others.size))])

    def pad_frame(self, target: np.ndarray) -> np.ndarray:
        """The ``[1, D]`` frame repeated after the target before the stop label.

        ``silence``: the VAE mu of digital silence (the same for every utterance).
        ``floor``: the utterance's own frame closest to that silence (its noise floor / room
        tone). With ``silence`` the model learns to stop only after perfectly clean silence,
        so a reference with background noise (whose floor the model copies) never reaches it
        and the stop never fires (EXP-009: +26 dB-down white noise on the reference raised
        the stop failures from 13% to 41%).
        """
        assert self.silence is not None
        if self.pad_mode == "silence" or target.shape[0] == 0:
            return self.silence
        d = ((target.astype(np.float32) - self.silence) ** 2).sum(axis=1)
        return target[int(np.argmin(d))].reshape(1, LATENT_DIM).astype(np.float32)

    def __getitem__(self, key: int | tuple[int, int]) -> dict[str, Any]:
        index, epoch = (key, 0) if isinstance(key, int) else (int(key[0]), int(key[1]))
        ex = self.examples[index]
        ref_ex = self.examples[self.reference_index(index, epoch)]
        target = self.latents.read(ex.uid)
        if self.pad_silence_frames > 0:
            assert self.silence is not None
            target = np.concatenate(
                [target, np.repeat(self.pad_frame(target), self.pad_silence_frames, axis=0)],
                axis=0,
            )
        ref = self.latents.read(ref_ex.uid)
        text_ids = text_segment_ids(self.tokenizer, self.spec, ex.text)
        room = self.max_seq_len - self.spec.fixed_len() - len(text_ids) - target.shape[0]
        ref_frames = min(ref.shape[0], self.max_ref_frames, max(room, self.min_ref_frames))
        ref = ref[:ref_frames]
        speaker = self.speakers.read(ref_ex.uid).reshape(-1)
        item: dict[str, Any] = pack_example(
            self.spec,
            text_ids,
            torch.from_numpy(target),
            torch.from_numpy(np.ascontiguousarray(ref)),
            torch.from_numpy(speaker),
            self.max_seq_len,
        )
        item["target_frames"] = int(target.shape[0])
        item["meta"] = {
            "utt_id": ex.uid,
            "ref_id": ref_ex.uid,
            "frontend_id": ex.frontend_id,
            "text": ex.text,
        }
        return item

    def collate(self, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return collate_packed(rows, self.spec)


# --------------------------------------------------------------------------- mixing

FRAME_RATE_HZ = 12.5  # VAE latent frames per second
WEIGHT_UNITS = ("utterances", "hours")


class SourceMixer:
    """Per-epoch index multiset whose source shares follow ``weights``.

    ``weights`` maps every source present in ``sources`` to a weight >= 0 (normalised by
    their sum; 0 drops the source). A source in the data without a weight, or a weight for a
    source with no utterance, is an error (typos must not silently change the mix).

    Per epoch: the counts ``round(samples_per_epoch * w)`` are fixed by largest remainder
    (they sum to ``samples_per_epoch`` and are the same every epoch). A source whose count
    ``c`` is larger than its ``n`` utterances contributes every utterance ``c // n`` times
    plus ``c % n`` drawn without replacement; otherwise ``c`` drawn without replacement. The
    draw depends only on (seed, epoch).
    """

    def __init__(
        self,
        sources: Sequence[str],
        weights: Mapping[str, float],
        *,
        samples_per_epoch: int | None = None,
        seed: int = 0,
        frames: Sequence[int] | None = None,
        unit: str = "utterances",
    ) -> None:
        if unit not in WEIGHT_UNITS:
            raise ValueError(f"source_weight_unit must be one of {WEIGHT_UNITS}, got {unit!r}")
        if unit == "hours" and frames is None:
            raise ValueError("source_weight_unit 'hours' needs the frames of every example")
        if not sources:
            raise ValueError("dataset is empty")
        if not weights:
            raise ValueError("source_weights is empty")
        src = np.asarray([str(s) for s in sources])
        present = sorted(set(src.tolist()))
        unknown = [s for s in present if s not in weights]
        if unknown:
            label = ["<missing>" if s == "" else s for s in unknown]
            raise ValueError(
                f"source_weights has no weight for source(s) {label} found in the data "
                f"(weights: {sorted(weights)}); give every source a weight (0 drops it)"
            )
        absent = sorted(str(s) for s in weights if str(s) not in present)
        if absent:
            raise ValueError(
                f"source_weights names source(s) {absent} with no utterance in the data "
                f"(present: {present})"
            )
        w = {str(k): float(v) for k, v in weights.items()}
        bad = {k: v for k, v in w.items() if not np.isfinite(v) or v < 0}
        if bad:
            raise ValueError(f"source weights must be finite and >= 0: {bad}")
        total_w = sum(w.values())
        if total_w <= 0:
            raise ValueError("source weights sum to 0")
        n_total = int(samples_per_epoch) if samples_per_epoch is not None else len(src)
        if n_total <= 0:
            raise ValueError(f"samples_per_epoch must be > 0, got {samples_per_epoch}")
        self.names = present
        self.seed = int(seed)
        self.samples_per_epoch = n_total
        self.unit = unit
        self.weights = {k: w[k] / total_w for k in present}
        self.members = {k: np.flatnonzero(src == k).astype(np.int64) for k in present}
        self._frames = None if frames is None else np.asarray(frames, dtype=np.int64)
        if self._frames is not None and self._frames.shape[0] != src.shape[0]:
            raise ValueError(f"frames has {self._frames.shape[0]} entries for {src.shape[0]}")
        # Draw shares: the weights themselves (utterances), or weights divided by the mean
        # length (hours), so that draws x mean length follows the weights.
        draw = dict(self.weights)
        if unit == "hours":
            assert self._frames is not None
            mean = {k: float(self._frames[self.members[k]].mean()) for k in present}
            bad_len = [k for k in present if self.weights[k] > 0 and mean[k] <= 0]
            if bad_len:
                raise ValueError(f"sources {bad_len} have no frames; cannot weight by hours")
            raw = {k: (self.weights[k] / mean[k] if self.weights[k] > 0 else 0.0) for k in present}
            norm = sum(raw.values())
            draw = {k: raw[k] / norm for k in present}
        self.draw_shares = draw
        # largest-remainder allocation of n_total over the draw shares
        exact = np.asarray([draw[k] * n_total for k in present])
        counts = np.floor(exact).astype(np.int64)
        rest = n_total - int(counts.sum())
        if rest > 0:
            order = np.argsort(-(exact - counts), kind="stable")
            counts[order[:rest]] += 1
        self.counts = {k: int(c) for k, c in zip(present, counts, strict=True)}

    def indices(self, epoch: int) -> np.ndarray:
        """The epoch's dataset indices (sorted; the batch sampler shuffles them)."""
        parts: list[np.ndarray] = []
        for i, name in enumerate(self.names):
            pool, count = self.members[name], self.counts[name]
            if count == 0:
                continue
            rng = np.random.default_rng([self.seed, int(epoch), 104729, i])
            reps, rem = divmod(count, pool.size)
            if reps:
                parts.append(np.tile(pool, reps))
            if rem:
                parts.append(rng.choice(pool, size=rem, replace=False))
        out = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        return np.sort(out)

    def summary(self) -> dict[str, Any]:
        """Per source: utterances, hours (when frames are known), weight, draws per epoch."""
        out: dict[str, Any] = {
            "samples_per_epoch": self.samples_per_epoch,
            "unit": self.unit,
            "sources": {},
        }
        expected_frames: dict[str, float] = {}
        if self._frames is not None:
            for name in self.names:
                pool = self.members[name]
                expected_frames[name] = self.counts[name] * float(self._frames[pool].mean())
        total_frames = sum(expected_frames.values()) or 1.0
        for name in self.names:
            pool = self.members[name]
            info: dict[str, Any] = {
                "utterances": int(pool.size),
                "weight": round(self.weights[name], 6),
                "per_epoch": self.counts[name],
                "share": round(self.counts[name] / self.samples_per_epoch, 6),
                "repeat_factor": round(self.counts[name] / pool.size, 4),
            }
            if self._frames is not None:
                info["hours"] = round(float(self._frames[pool].sum()) / FRAME_RATE_HZ / 3600, 3)
                info["hours_per_epoch"] = round(expected_frames[name] / FRAME_RATE_HZ / 3600, 3)
                info["hours_share"] = round(expected_frames[name] / total_frames, 6)
            out["sources"][name] = info
        return out


def source_mix_report(dataset: PrecomputedTtsDataset) -> dict[str, Any]:
    """Utterances / hours per source of a dataset (no weights needed; for logging)."""
    frames: dict[str, int] = defaultdict(int)
    for ex in dataset.examples:
        frames[ex.source] += ex.frames
    total = sum(frames.values()) or 1
    return {
        (k or "<missing>"): {
            "utterances": int(dataset.stats.sources[k]),
            "hours": round(v / FRAME_RATE_HZ / 3600, 3),
            "hours_share": round(v / total, 6),
        }
        for k, v in sorted(frames.items())
    }


# --------------------------------------------------------------------------- sampler


class LengthBucketBatchSampler:
    """Length-bucketed batches; order is a pure function of (seed, epoch). Yields (idx, epoch).

    Per epoch: shuffle, cut into chunks of ``batch_size * bucket_size_multiplier``, sort each
    chunk by length, cut into batches, shuffle the batches, then give every rank the same
    number of batches.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        bucket_size_multiplier: int = 50,
        mixer: SourceMixer | None = None,
    ) -> None:
        if not lengths:
            raise ValueError("dataset is empty")
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.chunk = self.batch_size * max(1, int(bucket_size_multiplier))
        self.epoch = 0
        self.mixer = mixer

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _epoch_size(self) -> int:
        return self.mixer.samples_per_epoch if self.mixer is not None else len(self.lengths)

    def _all_batches(self) -> list[list[int]]:
        rng = np.random.default_rng([self.seed, self.epoch, 7919])
        if self.mixer is None:
            n = len(self.lengths)
            order = rng.permutation(n) if self.shuffle else np.arange(n)
        else:  # the epoch's multiset of indices, then the same bucketing as below
            pool = self.mixer.indices(self.epoch)
            n = len(pool)
            order = pool[rng.permutation(n)] if self.shuffle else pool
        batches: list[list[int]] = []
        for start in range(0, n, self.chunk):
            chunk = order[start : start + self.chunk]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            for b in range(0, len(chunk), self.batch_size):
                batch = chunk[b : b + self.batch_size].tolist()
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)
        if self.shuffle:
            perm = rng.permutation(len(batches))
            batches = [batches[i] for i in perm]
        return batches

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        batches = self._all_batches()
        per_rank = len(batches) // self.world_size
        mine = batches[: per_rank * self.world_size][self.rank :: self.world_size]
        for batch in mine:
            yield [(i, self.epoch) for i in batch]

    def __len__(self) -> int:
        n = self._epoch_size()
        total = 0
        for start in range(0, n, self.chunk):
            size = min(self.chunk, n - start)
            total += size // self.batch_size
            if not self.drop_last and size % self.batch_size:
                total += 1
        return total // self.world_size


# --------------------------------------------------------------------------- factory


def build_train_data(
    data_dir: str | None = None,
    *,
    manifest: str | None = None,
    latents_dir: str | None = None,
    speaker_dir: str | None = None,
    hf_dir: str | None = None,
    tokenizer_extension: bool = False,
    extended_dir: str | None = None,
    init_strategy: str = "related",
    init_seed: int = 0,
    expected_vae_sha256: str | None = None,
    style: str = "D",
    split: str | None = "train",
    max_seq_len: int = 2048,
    min_target_frames: int = 13,
    max_target_frames: int = 400,
    max_ref_frames: int = 250,
    min_ref_frames: int = 25,
    pad_silence_frames: int = 6,
    silence_latent: str | None = "auto",
    pad_mode: str = "silence",
    ref_fallback: str = "drop",
    bucket_size_multiplier: int = 50,
    seed: int = 0,
    source_weights: Mapping[str, float] | None = None,
    source_key: str = "source",
    samples_per_epoch: int | None = None,
    source_weight_unit: str = "utterances",
    exclude_sources: Sequence[str] | None = None,
) -> TrainData:
    """Data factory for ``data.target`` (see the module docstring).

    ``data_dir``: pipeline output (``latents/ speaker/ manifest/ text/ splits/``).
    Or ``manifest`` (merged JSONL) with ``latents_dir`` / ``speaker_dir``.
    ``silence_latent``: ``auto`` (VAE mu of silence, computed once and cached), a ``.npy``
    path, or ``null`` (only with ``pad_silence_frames: 0``).
    ``pad_mode``: what the ``pad_silence_frames`` frames are: ``silence`` (that latent) or
    ``floor`` (the utterance's own frame closest to it; :meth:`PrecomputedTtsDataset.pad_frame`).
    ``source_weights``: ``{source: weight}`` over the values of ``row[source_key]``
    (normalised; every source in the data needs a weight, 0 drops it). ``null`` = no mixing.
    ``samples_per_epoch``: utterances drawn per epoch when mixing (default: kept utterances).
    ``source_weight_unit``: ``utterances`` or ``hours`` (module doc).
    ``exclude_sources``: dataset names (the row's ``source``) never used, whatever the split
    (e.g. ``[jsut]``). Applied before mixing, so ``source_weights`` need not name them.
    """
    from hojo_jp.train.model_builder import (
        HOJO_VAE_SHA256,
        VAE_REL,
        file_sha256,
        load_tokenizer,
        resolve_package,
        silence_latent_for,
    )

    if data_dir is not None:
        root = Path(data_dir).expanduser()
        rows = load_pipeline_rows(root)
        latents_dir = latents_dir or str(root / "latents")
        speaker_dir = speaker_dir or str(root / "speaker")
    elif manifest is not None:
        if latents_dir is None or speaker_dir is None:
            raise ValueError("manifest needs latents_dir and speaker_dir")
        rows = list(_read_jsonl(Path(manifest).expanduser()))
    else:
        raise ValueError("give data_dir (pipeline output) or manifest + latents_dir + speaker_dir")

    latents = ShardStore(latents_dir)
    package = resolve_package(
        hf_dir,
        tokenizer_extension=tokenizer_extension,
        extended_dir=extended_dir,
        init_strategy=init_strategy,
        init_seed=init_seed,
    )
    expected = expected_vae_sha256
    if expected is None:
        vae = package / VAE_REL
        expected = file_sha256(vae) if vae.is_file() else HOJO_VAE_SHA256
    check_vae_sha256(latents.meta, expected, str(latents_dir))
    if int(latents.row_dim) != LATENT_DIM:
        raise ValueError(f"{latents_dir}: row_dim {latents.row_dim} != {LATENT_DIM}")
    speakers = open_speaker_store(speaker_dir)

    sil: np.ndarray | None = None
    if pad_silence_frames > 0:
        if silence_latent in (None, ""):
            raise ValueError("pad_silence_frames > 0 needs silence_latent (auto or .npy)")
        sil = (
            silence_latent_for(package)
            if silence_latent == "auto"
            else np.load(str(silence_latent)).astype(np.float32)
        )

    tokenizer = load_tokenizer(package, max_seq_len)
    ds = PrecomputedTtsDataset(
        rows,
        latents,
        speakers,
        tokenizer,
        style=style,
        split=split,
        max_seq_len=max_seq_len,
        min_target_frames=min_target_frames,
        max_target_frames=max_target_frames,
        max_ref_frames=max_ref_frames,
        min_ref_frames=min_ref_frames,
        pad_silence_frames=pad_silence_frames,
        silence_latent=sil,
        pad_mode=pad_mode,
        ref_fallback=ref_fallback,
        seed=seed,
        source_key=source_key,
        exclude_sources=exclude_sources or (),
    )
    lengths = ds.lengths()
    mixer = make_source_mixer(
        ds,
        source_weights,
        samples_per_epoch=samples_per_epoch,
        seed=seed,
        unit=source_weight_unit,
    )

    def sampler_factory(batch_size: int, **kw: Any) -> LengthBucketBatchSampler:
        return LengthBucketBatchSampler(
            lengths,
            batch_size,
            bucket_size_multiplier=bucket_size_multiplier,
            mixer=mixer,
            **kw,
        )

    return TrainData(dataset=ds, collate_fn=ds.collate, batch_sampler_factory=sampler_factory)


def make_source_mixer(
    dataset: PrecomputedTtsDataset,
    source_weights: Mapping[str, float] | None,
    *,
    samples_per_epoch: int | None = None,
    seed: int = 0,
    unit: str = "utterances",
) -> SourceMixer | None:
    """Log the per-source makeup and build the mixer (``None`` without ``source_weights``)."""
    report = source_mix_report(dataset)
    if source_weights is None:
        if samples_per_epoch is not None:
            raise ValueError("samples_per_epoch needs source_weights")
        if len(report) > 1 or "<missing>" not in report:
            logger.info("sources (no mixing): {}", report)
        return None
    mixer = SourceMixer(
        dataset.sources(),
        source_weights,
        samples_per_epoch=samples_per_epoch,
        seed=seed,
        frames=[ex.frames for ex in dataset.examples],
        unit=unit,
    )
    dataset.stats.mixing = mixer.summary()
    logger.info("source mixing: {}", dataset.stats.mixing)
    return mixer
