"""After all shards are written: dedup, speaker clustering and leak-free train/val/test split.

Reads ``manifest/*.jsonl`` and the ``speaker`` store of an output directory (only shards
with a done marker) and writes::

    splits/assignments.jsonl   utterance_id, source, split (or null), excluded reason,
                               voice_cluster_id, split_group_id, duplicate_of
    splits/report.json         dedup stats, cluster summary, split stats, leakage report

Works the same on one pipeline output and on a merged directory
(``hojo_jp.data.merge``); a row's ``source`` column (set by the merge) wins over its
``dataset_id``.

Settings come from ``runtime.postprocess`` in the pipeline config (all optional)::

    dedup: {...}              # DedupConfig fields (near_text_fields: [text, asr_text, reading])
    voice_threshold: 0.92
    split_threshold: 0.92
    ratios: {train: 0.98, val: 0.01, test: 0.01}
    seed: 0
    text_leak_policy: drop_train
    latent_fingerprints: false  # mean/std of latents as an extra near-duplicate check
    quality_metric: quality.dnsmos_ovrl
    group_by: {gol: game_id}    # split unit: all speakers sharing this manifest column
                                # (per source) go to one split (held-out games)
    pin:                        # whole split groups fixed to a split before the filling
      - {source: jsut, split: test}
      - {source: gol, field: game_id, values: [g1, g2], split: test}
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hojo_jp.data.pipeline.dedup import DedupConfig, UtteranceRecord, deduplicate
from hojo_jp.data.pipeline.split import (
    assign_splits,
    build_speaker_profiles,
    check_leakage,
    cluster_speakers,
    merge_split_groups,
)
from hojo_jp.data.pipeline.writer import read_jsonl

__all__ = ["load_records", "postprocess", "read_store_rows"]

_KNOWN = {
    "dedup",
    "voice_threshold",
    "split_threshold",
    "ratios",
    "seed",
    "text_leak_policy",
    "latent_fingerprints",
    "quality_metric",
    "group_by",
    "pin",
}
_DTYPES = {"float16": "<f2", "float32": "<f4"}


def _done_shards(out: Path) -> list[int]:
    return sorted(
        int(m.name[len("shard-") : len("shard-") + 5])
        for m in (out / "shards").glob("shard-*.done.json")
    )


def _load(
    out_dir: str | Path, quality_metric: str, extra_fields: Sequence[str] = ()
) -> tuple[list[UtteranceRecord], dict[str, dict[str, Any]]]:
    out = Path(out_dir)
    records: list[UtteranceRecord] = []
    extras: dict[str, dict[str, Any]] = {}
    for shard in _done_shards(out):
        for row in read_jsonl(out / "manifest" / f"shard-{shard:05d}.jsonl"):
            q = (row.get("metrics") or {}).get(quality_metric)
            key = row["utterance_id"]
            records.append(
                UtteranceRecord(
                    key=key,
                    source=str(row.get("source") or row["dataset_id"]),
                    speaker_key=f"{row['dataset_id']}/{row['speaker_id']}",
                    text=row["text_raw"],
                    reading=row.get("reading"),
                    duration=float(row["duration"]),
                    audio_sha256=str(row.get("audio_sha256") or ""),
                    shard=shard,
                    quality=None if q is None else float(q),
                    asr_text=row.get("asr_text"),
                )
            )
            if extra_fields:
                extras[key] = {f: row.get(f) for f in extra_fields}
    return records, extras


def load_records(
    out_dir: str | Path, *, quality_metric: str = "quality.dnsmos_ovrl"
) -> list[UtteranceRecord]:
    """Accepted utterances of all completed shards (rows without a speaker embedding skipped)."""
    return _load(out_dir, quality_metric)[0]


def read_store_rows(root: str | Path, keys: Sequence[str]) -> tuple[np.ndarray, list[bool]]:
    """Rows of a shard-v1 store for ``keys`` as ``[N, row_dim]`` float32 (first row of each).

    Reads every ``.bin`` once (memory map) instead of opening a file per key. The second
    value says which keys were found; missing keys get a zero row.
    """
    store = Path(root)
    meta = json.loads((store / "meta.json").read_text("utf-8"))
    row_dim = int(meta["row_dim"])
    dtype = np.dtype(_DTYPES[meta["dtype"]])
    wanted = {k: i for i, k in enumerate(keys)}
    out = np.zeros((len(keys), row_dim), dtype=np.float32)
    found = [False] * len(keys)
    for idx in sorted(store.glob("shard-*.idx")):
        hits: list[tuple[int, int]] = []
        with idx.open("r", encoding="utf-8", newline="\n") as fh:
            for line in fh:
                if not line.endswith("\n"):
                    break
                key, offset, _rows = line[:-1].split("\t")
                pos = wanted.get(key)
                if pos is not None:
                    hits.append((pos, int(offset)))
        if not hits:
            continue
        mm = np.memmap(idx.with_suffix(".bin"), dtype=dtype, mode="r")
        for pos, byte_offset in hits:
            start = byte_offset // dtype.itemsize
            out[pos] = np.asarray(mm[start : start + row_dim], dtype=np.float32)
            found[pos] = True
        del mm
    return out, found


def _latent_fingerprints(root: Path, keys: Sequence[str]) -> np.ndarray:
    meta = json.loads((root / "meta.json").read_text("utf-8"))
    row_dim = int(meta["row_dim"])
    dtype = np.dtype(_DTYPES[meta["dtype"]])
    wanted = {k: i for i, k in enumerate(keys)}
    out = np.zeros((len(keys), 2 * row_dim), dtype=np.float32)
    for idx in sorted(root.glob("shard-*.idx")):
        mm = None
        with idx.open("r", encoding="utf-8", newline="\n") as fh:
            for line in fh:
                if not line.endswith("\n"):
                    break
                key, off, rows = line[:-1].split("\t")
                pos = wanted.get(key)
                if pos is None:
                    continue
                if mm is None:
                    mm = np.memmap(idx.with_suffix(".bin"), dtype=dtype, mode="r")
                start = int(off) // dtype.itemsize
                x = np.asarray(mm[start : start + int(rows) * row_dim], dtype=np.float32).reshape(
                    -1, row_dim
                )
                out[pos] = np.concatenate([x.mean(0), x.std(0)])
    return out


def _parse_pins(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("runtime.postprocess.pin must be a list of {source, field, values, split}")
    pins: list[dict[str, Any]] = []
    for rule in raw:
        if not isinstance(rule, Mapping) or "split" not in rule:
            raise ValueError(f"pin rule needs at least 'split': {rule!r}")
        unknown = set(rule) - {"source", "field", "values", "split"}
        if unknown:
            raise ValueError(f"pin rule: unknown keys {sorted(unknown)}")
        if ("field" in rule) != ("values" in rule):
            raise ValueError(f"pin rule: give both 'field' and 'values' or neither: {rule!r}")
        values = rule.get("values")
        pins.append(
            {
                "source": rule.get("source"),
                "field": rule.get("field"),
                "values": None if values is None else {str(v) for v in values},
                "split": str(rule["split"]),
            }
        )
    return pins


def _pin_matches(
    rule: Mapping[str, Any], record: UtteranceRecord, extra: Mapping[str, Any]
) -> bool:
    if rule["source"] is not None and record.source != rule["source"]:
        return False
    if rule["field"] is not None:
        value = extra.get(rule["field"])
        return value is not None and str(value) in rule["values"]
    return True


def postprocess(out_dir: str | Path, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    settings = dict(settings or {})
    unknown = sorted(set(settings) - _KNOWN)
    if unknown:
        raise ValueError(f"runtime.postprocess: unknown keys {unknown}")
    group_by: dict[str, str] = {str(k): str(v) for k, v in (settings.get("group_by") or {}).items()}
    pins = _parse_pins(settings.get("pin"))
    extra_fields = sorted(set(group_by.values()) | {p["field"] for p in pins if p["field"]})
    out = Path(out_dir)
    all_records, extras = _load(
        out, settings.get("quality_metric", "quality.dnsmos_ovrl"), extra_fields
    )
    emb_all, found = read_store_rows(out / "speaker", [r.key for r in all_records])
    has_emb = {r.key for r, ok in zip(all_records, found, strict=True) if ok}
    records = [r for r in all_records if r.key in has_emb]
    missing_emb = [r.key for r in all_records if r.key not in has_emb]
    emb = (
        emb_all[np.asarray(found, dtype=bool)] if records else np.zeros((0, 256), dtype=np.float32)
    )
    fingerprints = None
    if settings.get("latent_fingerprints") and records:
        fingerprints = _latent_fingerprints(out / "latents", [r.key for r in records])

    dd_cfg = DedupConfig(**dict(settings.get("dedup") or {}))
    dedup = deduplicate(records, emb, fingerprints, dd_cfg)
    kept_idx = [i for i, r in enumerate(records) if r.key in dedup.keep]
    kept = [records[i] for i in kept_idx]
    kept_emb = emb[kept_idx]

    seed = int(settings.get("seed", 0))
    profiles = build_speaker_profiles(kept, kept_emb, seed=seed)
    clusters = cluster_speakers(
        profiles,
        voice_threshold=float(settings.get("voice_threshold", 0.92)),
        split_threshold=float(settings.get("split_threshold", 0.92)),
    )
    unit_members: dict[str, set[str]] = defaultdict(set)
    for r in kept:
        field = group_by.get(r.source)
        value = extras.get(r.key, {}).get(field) if field else None
        if value not in (None, ""):
            unit_members[f"{r.source}:{field}={value}"].add(r.speaker_key)
    voice_groups = len(set(clusters.split_group.values()))
    if unit_members:
        clusters.split_group = merge_split_groups(clusters, unit_members.values())

    pinned: dict[str, str] = {}
    pin_conflicts: dict[str, list[str]] = {}
    if pins:
        for r in kept:
            for rule in pins:
                if not _pin_matches(rule, r, extras.get(r.key, {})):
                    continue
                group = clusters.split_group.get(r.speaker_key) or f"sg:{r.speaker_key}"
                previous = pinned.setdefault(group, rule["split"])
                if previous != rule["split"]:
                    pin_conflicts.setdefault(group, sorted({previous, rule["split"]}))
                break
        if pin_conflicts:
            sample = dict(list(pin_conflicts.items())[:5])
            raise ValueError(
                f"pin rules put {len(pin_conflicts)} split groups into two splits "
                f"(voices or group_by units link them), e.g. {sample}"
            )

    split = assign_splits(
        kept,
        clusters,
        settings.get("ratios"),
        seed,
        text_leak_policy=str(settings.get("text_leak_policy", "drop_train")),
        pinned=pinned,
    )
    leakage = check_leakage(kept, split, clusters, speaker_embeddings=kept_emb)

    split_dir = out / "splits"
    split_dir.mkdir(exist_ok=True)
    tmp = split_dir / "assignments.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as fh:
        for r in all_records:
            excluded: str | None = None
            duplicate_of: str | None = None
            if r.key in dedup.dropped:
                excluded, duplicate_of = dedup.dropped[r.key]
            elif r.key in split.excluded:
                excluded = split.excluded[r.key]
            elif r.key not in has_emb:
                excluded = "no_speaker_embedding"
            row = {
                "utterance_id": r.key,
                "source": r.source,
                "split": split.split_of.get(r.key),
                "excluded": excluded,
                "duplicate_of": duplicate_of,
                "voice_cluster_id": clusters.voice_cluster.get(r.speaker_key),
                "split_group_id": clusters.split_group.get(r.speaker_key),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(split_dir / "assignments.jsonl")

    by_key = {r.key: r for r in records}
    pair_counts: Counter[tuple[str, str]] = Counter()
    for key, (_reason, dup) in dedup.dropped.items():
        a, b = by_key[key], by_key[dup]
        if a.source != b.source:
            pair_counts[(a.speaker_key, b.speaker_key)] += 1
    by_source: dict[str, dict[str, Any]] = {}
    for r in all_records:
        entry = by_source.setdefault(
            r.source, {"utterances": 0, "hours": 0.0, "dropped": 0, "splits": Counter()}
        )
        entry["utterances"] += 1
        entry["hours"] += r.duration / 3600.0
        if r.key in dedup.dropped or r.key in split.excluded or r.key not in has_emb:
            entry["dropped"] += 1
        else:
            entry["splits"][split.split_of.get(r.key)] += 1
    for entry in by_source.values():
        entry["hours"] = round(entry["hours"], 3)
        entry["splits"] = dict(sorted(entry["splits"].items(), key=lambda kv: str(kv[0])))

    summary = {
        "records": len(all_records),
        "without_speaker_embedding": len(missing_emb),
        "dedup_dropped": len(dedup.dropped),
        "dedup_cross_source": int(dedup.stats.get("cross_source", 0)),
        "excluded_by_split": len(split.excluded),
        "clusters": clusters.summary(),
        "split_groups_before_group_by": voice_groups,
        "group_by_units": len(unit_members),
        "pinned_groups": len(pinned),
        "split_counts": {
            s: sum(1 for v in split.split_of.values() if v == s)
            for s in sorted(set(split.split_of.values()))
        },
        "by_source": dict(sorted(by_source.items())),
        "leakage_ok": leakage.ok,
        "warnings": split.warnings,
    }
    report = {
        "summary": summary,
        "dedup": dedup.to_json(),
        "dedup_cross_source_speakers": [
            {"dropped_speaker": a, "kept_speaker": b, "utterances": n}
            for (a, b), n in sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:200]
        ],
        "split": split.to_json(),
        "leakage": leakage.to_json(),
        "settings": settings,
    }
    (split_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", "utf-8"
    )
    return report
