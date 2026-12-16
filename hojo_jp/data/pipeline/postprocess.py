"""After all shards are written: dedup, speaker clustering and leak-free train/val/test split.

Reads ``manifest/*.jsonl`` and the ``speaker`` store of an output directory (only shards
with a done marker) and writes::

    splits/assignments.jsonl   utterance_id, split (or null), excluded reason, voice_cluster_id,
                               split_group_id, duplicate_of
    splits/report.json         dedup stats, cluster summary, split stats, leakage report

Settings come from ``runtime.postprocess`` in the pipeline config (all optional)::

    dedup: {...}              # DedupConfig fields
    voice_threshold: 0.92
    split_threshold: 0.92
    ratios: {train: 0.98, val: 0.01, test: 0.01}
    seed: 0
    text_leak_policy: drop_train
    latent_fingerprints: false  # mean/std of latents as an extra near-duplicate check
    quality_metric: quality.dnsmos_ovrl
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from hojo_jp.data.pipeline.dedup import DedupConfig, UtteranceRecord, deduplicate
from hojo_jp.data.pipeline.split import (
    assign_splits,
    build_speaker_profiles,
    check_leakage,
    cluster_speakers,
)
from hojo_jp.data.pipeline.writer import ShardStoreReader, read_jsonl

__all__ = ["load_records", "postprocess"]

_KNOWN = {
    "dedup",
    "voice_threshold",
    "split_threshold",
    "ratios",
    "seed",
    "text_leak_policy",
    "latent_fingerprints",
    "quality_metric",
}


def load_records(
    out_dir: str | Path, *, quality_metric: str = "quality.dnsmos_ovrl"
) -> list[UtteranceRecord]:
    """Accepted utterances of all completed shards (rows without a speaker embedding skipped)."""
    out = Path(out_dir)
    records: list[UtteranceRecord] = []
    for marker in sorted((out / "shards").glob("shard-*.done.json")):
        shard = int(marker.name[len("shard-") : len("shard-") + 5])
        for row in read_jsonl(out / "manifest" / f"shard-{shard:05d}.jsonl"):
            q = (row.get("metrics") or {}).get(quality_metric)
            records.append(
                UtteranceRecord(
                    key=row["utterance_id"],
                    source=row["dataset_id"],
                    speaker_key=f"{row['dataset_id']}/{row['speaker_id']}",
                    text=row["text_raw"],
                    reading=row.get("reading"),
                    duration=float(row["duration"]),
                    audio_sha256=str(row.get("audio_sha256") or ""),
                    shard=shard,
                    quality=None if q is None else float(q),
                )
            )
    return records


def postprocess(out_dir: str | Path, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    settings = dict(settings or {})
    unknown = sorted(set(settings) - _KNOWN)
    if unknown:
        raise ValueError(f"runtime.postprocess: unknown keys {unknown}")
    out = Path(out_dir)
    all_records = load_records(
        out, quality_metric=settings.get("quality_metric", "quality.dnsmos_ovrl")
    )
    speaker = ShardStoreReader(out / "speaker")
    records = [r for r in all_records if r.key in speaker]
    missing_emb = [r.key for r in all_records if r.key not in speaker]
    emb = (
        np.stack([speaker.read(r.key)[0] for r in records]).astype(np.float32)
        if records
        else np.zeros((0, 256), dtype=np.float32)
    )
    fingerprints = None
    if settings.get("latent_fingerprints") and records:
        lat = ShardStoreReader(out / "latents")
        fingerprints = np.stack(
            [np.concatenate([(x := lat.read(r.key)).mean(0), x.std(0)]) for r in records]
        ).astype(np.float32)

    dd_cfg = DedupConfig(**dict(settings.get("dedup") or {}))
    dedup = deduplicate(records, emb, fingerprints, dd_cfg)
    kept_idx = [i for i, r in enumerate(records) if r.key in dedup.keep]
    kept = [records[i] for i in kept_idx]
    kept_emb = emb[kept_idx]

    profiles = build_speaker_profiles(kept, kept_emb, seed=int(settings.get("seed", 0)))
    clusters = cluster_speakers(
        profiles,
        voice_threshold=float(settings.get("voice_threshold", 0.92)),
        split_threshold=float(settings.get("split_threshold", 0.92)),
    )
    split = assign_splits(
        kept,
        clusters,
        settings.get("ratios"),
        int(settings.get("seed", 0)),
        text_leak_policy=str(settings.get("text_leak_policy", "drop_train")),
    )
    leakage = check_leakage(kept, split, clusters, speaker_embeddings=kept_emb)

    split_dir = out / "splits"
    split_dir.mkdir(exist_ok=True)
    with (split_dir / "assignments.jsonl").open("w", encoding="utf-8") as fh:
        for r in all_records:
            excluded: str | None = None
            duplicate_of: str | None = None
            if r.key in dedup.dropped:
                excluded, duplicate_of = dedup.dropped[r.key]
            elif r.key in split.excluded:
                excluded = split.excluded[r.key]
            elif r.key not in speaker:
                excluded = "no_speaker_embedding"
            row = {
                "utterance_id": r.key,
                "split": split.split_of.get(r.key),
                "excluded": excluded,
                "duplicate_of": duplicate_of,
                "voice_cluster_id": clusters.voice_cluster.get(r.speaker_key),
                "split_group_id": clusters.split_group.get(r.speaker_key),
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "records": len(all_records),
        "without_speaker_embedding": len(missing_emb),
        "dedup_dropped": len(dedup.dropped),
        "excluded_by_split": len(split.excluded),
        "clusters": clusters.summary(),
        "split_counts": {
            s: sum(1 for v in split.split_of.values() if v == s)
            for s in sorted(set(split.split_of.values()))
        },
        "leakage_ok": leakage.ok,
        "warnings": split.warnings,
    }
    report = {
        "summary": summary,
        "dedup": dedup.to_json(),
        "split": split.to_json(),
        "leakage": leakage.to_json(),
        "settings": settings,
    }
    (split_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", "utf-8"
    )
    return report
