"""Unseen-speaker zero-shot eval sets built from the preprocessed (merged) dataset.

The merged data (``manifest/``, ``text/``, ``splits/``, ``latents/``, ``speaker/``) keeps no
raw audio, so both the speaker prompt and the real recording of the target sentence are
*VAE reconstructions* of the stored latents (unscaled posterior mu, 12.5 Hz). That is the
same signal path the model's own output goes through, so speaker similarity and the ASR
floor are measured against what the VAE can represent, not against the studio recording.

Selection (:func:`select_pairs`, deterministic for a given input and ``seed``):

1. Rows of one ``source`` / ``split`` that are not ``excluded`` and have an ``analysis``
   (optionally only some ``game_ids``, prefix match; EXP-004 lists 8-char prefixes).
2. Speakers: ``speaker_id`` (gol: ``gol/<game>/<hash>``) or, for corpora without speaker
   ids (FLEURS ja: ``speaker_id`` is ``fleurs_ja/<sentence id>``), pseudo speakers from a
   complete-linkage agglomerative clustering of the per-utterance ECAPA embeddings
   (cosine similarity, ``cluster_threshold``). Clusters of one utterance are dropped.
3. Per speaker one reference of ``min_ref_s``..``max_ref_s`` seconds, ranked by
   ``sha256(f"{seed}:ref:{uid}")``; every target of that speaker uses it.
4. Targets: other utterances of ``min_target_s``..``max_target_s`` seconds whose
   normalized text differs from the reference, ranked by ``sha256(f"{seed}:tgt:{uid}")``.
   A sentence is used once in the whole set (FLEURS has several readers per sentence).
5. Speakers are ordered by ``sha256(f"{seed}:spk:{speaker}")`` and visited round-robin,
   at most ``max_per_speaker`` targets each and ``max_items`` in total.

CLI::

    python -m hojo_jp.eval.sets.zeroshot --data-dir /workspace/data/p2/merged \\
        --source fleurs_ja --out-dir OUT --vae-package /path/to/hf_package
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hojo_jp.eval.manifest import EvalItem, EvalSet

SPEAKER_MODES: tuple[str, ...] = ("speaker_id", "embedding")
EVAL_SET_FILE = "eval_set.json"
PAIRS_FILE = "pairs.jsonl"
BUILD_INFO_FILE = "build_info.json"
LICENSES: dict[str, str] = {
    "fleurs_ja": "google/fleurs (CC-BY-4.0). Audio here is a VAE reconstruction of the data.",
}

Decoder = Callable[[np.ndarray], tuple[np.ndarray, int]]


@dataclass(frozen=True)
class ZeroShotPair:
    target_uid: str
    reference_uid: str
    speaker: str
    source: str
    #: Scoring text = ``analysis["text"]`` (``text_raw`` if missing).
    text: str
    #: Model input (``render_tagged(analysis, style).text``).
    synth_text: str
    frontend_id: str
    target_duration_s: float
    reference_duration_s: float
    game_id: str | None = None
    #: Transcript of the reference (for systems that take a prompt text).
    reference_text: str | None = None


# --------------------------------------------------------------------------- helpers


def _rank(seed: int, kind: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{kind}:{key}".encode()).hexdigest()


def _render(analysis: Mapping[str, Any], style: str) -> tuple[str, str]:
    """(text, frontend_id) of one stored analysis. Tests replace this function."""
    from hojo_jp.text import Analysis, render_tagged

    out = render_tagged(Analysis.from_dict(analysis), style)
    return out.text, out.frontend_id


def _uid(row: Mapping[str, Any]) -> str:
    uid = row.get("utterance_id", row.get("utt_id"))
    if uid is None:
        raise KeyError("row has no utterance_id")
    return str(uid)


def _text(row: Mapping[str, Any]) -> str:
    analysis = row.get("analysis") or {}
    return str(analysis.get("text") or row.get("text_raw") or "")


def _text_key(row: Mapping[str, Any]) -> str:
    """Normalized sentence used to detect 'same text' (NFKC, no punctuation/space)."""
    from hojo_jp.eval.textnorm import normalize_standard

    analysis = row.get("analysis") or {}
    return normalize_standard(str(analysis.get("normalized_text") or _text(row)))


def _as_prefixes(game_ids: str | Iterable[str] | None) -> tuple[str, ...] | None:
    if game_ids is None:
        return None
    if isinstance(game_ids, str):
        game_ids = [game_ids]
    out = tuple(str(g) for g in game_ids if str(g))
    return out or None


def eligible_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    source: str,
    split: str | None = "test",
    game_ids: str | Iterable[str] | None = None,
) -> list[Mapping[str, Any]]:
    """Rows of ``source`` / ``split``, not excluded, with an analysis (game prefix filter)."""
    prefixes = _as_prefixes(game_ids)
    out: list[Mapping[str, Any]] = []
    for row in rows:
        if row.get("source") != source or row.get("excluded") or row.get("analysis") is None:
            continue
        if split is not None and row.get("split") != split:
            continue
        if prefixes is not None:
            gid = row.get("game_id")
            if gid is None or not any(str(gid).startswith(p) for p in prefixes):
                continue
        out.append(row)
    return out


def cluster_embeddings(embeddings: Mapping[str, np.ndarray], threshold: float) -> dict[str, int]:
    """Complete-linkage agglomerative clustering on cosine similarity (numpy only).

    Two clusters are merged while the *lowest* pairwise similarity between their members
    is >= ``threshold``; the most similar pair is merged first (ties: lowest index, uids
    sorted). Cluster numbers follow the sorted order of each cluster's first uid.
    O(n^2) memory, O(n^3) time in the worst case: meant for hundreds of utterances.
    """
    uids = sorted(embeddings)
    if not uids:
        return {}
    x = np.stack([np.asarray(embeddings[u], dtype=np.float64).reshape(-1) for u in uids])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(x)) or np.any(norms == 0):
        raise ValueError("embeddings must be finite and non-zero")
    x = x / norms
    n = len(uids)
    link = x @ x.T
    np.fill_diagonal(link, -np.inf)
    members: list[list[int]] = [[i] for i in range(n)]
    for _ in range(n - 1):
        flat = int(np.argmax(link))
        i, j = divmod(flat, n)
        if not link[i, j] >= threshold:
            break
        if j < i:
            i, j = j, i
        members[i].extend(members[j])
        members[j] = []
        merged = np.minimum(link[i], link[j])
        link[i, :] = merged
        link[:, i] = merged
        link[i, i] = -np.inf
        link[j, :] = -np.inf
        link[:, j] = -np.inf
    labels: dict[str, int] = {}
    for number, group in enumerate(g for g in members if g):
        for idx in group:
            labels[uids[idx]] = number
    return labels


def _speaker_groups(
    rows: Sequence[Mapping[str, Any]],
    *,
    source: str,
    speaker_mode: str,
    embeddings: Mapping[str, np.ndarray] | None,
    cluster_threshold: float,
) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    if speaker_mode == "speaker_id":
        for row in rows:
            spk = row.get("speaker_id")
            if spk:
                groups.setdefault(str(spk), []).append(row)
        return groups
    if speaker_mode != "embedding":
        raise ValueError(f"speaker_mode must be one of {SPEAKER_MODES}, got {speaker_mode!r}")
    if embeddings is None:
        raise ValueError("speaker_mode='embedding' needs embeddings")
    by_uid = {_uid(r): r for r in rows if _uid(r) in embeddings}
    labels = cluster_embeddings({u: embeddings[u] for u in by_uid}, cluster_threshold)
    for uid in sorted(by_uid):
        groups.setdefault(f"{source}/pseudo-{labels[uid]:03d}", []).append(by_uid[uid])
    return {spk: g for spk, g in groups.items() if len(g) >= 2}


# --------------------------------------------------------------------------- selection


def select_pairs(
    rows: Iterable[Mapping[str, Any]],
    *,
    source: str,
    split: str | None = "test",
    max_items: int = 300,
    max_per_speaker: int = 4,
    min_ref_s: float = 2.0,
    max_ref_s: float = 10.0,
    min_target_s: float = 1.0,
    max_target_s: float = 15.0,
    speaker_mode: str = "speaker_id",
    embeddings: Mapping[str, np.ndarray] | None = None,
    cluster_threshold: float = 0.75,
    game_ids: str | Iterable[str] | None = None,
    style: str = "D",
    seed: int = 0,
) -> list[ZeroShotPair]:
    """Deterministic (reference, target) pairs of unseen speakers; see the module docstring."""
    if max_items <= 0 or max_per_speaker <= 0:
        return []
    cand = eligible_rows(rows, source=source, split=split, game_ids=game_ids)
    groups = _speaker_groups(
        cand,
        source=source,
        speaker_mode=speaker_mode,
        embeddings=embeddings,
        cluster_threshold=cluster_threshold,
    )

    # Per speaker: the reference and the ranked target queue.
    plans: dict[str, tuple[Mapping[str, Any], list[Mapping[str, Any]]]] = {}
    for spk, group in groups.items():
        refs = [r for r in group if min_ref_s <= float(r.get("duration") or 0.0) <= max_ref_s]
        if not refs:
            continue
        ref = min(refs, key=lambda r: _rank(seed, "ref", _uid(r)))
        ref_uid, ref_key = _uid(ref), _text_key(ref)
        targets = [
            r
            for r in group
            if _uid(r) != ref_uid
            and min_target_s <= float(r.get("duration") or 0.0) <= max_target_s
            and _text_key(r)
            and _text_key(r) != ref_key
        ]
        if targets:
            targets.sort(key=lambda r: _rank(seed, "tgt", _uid(r)))
            plans[spk] = (ref, targets)

    order = sorted(plans, key=lambda s: _rank(seed, "spk", s))
    cursor = dict.fromkeys(order, 0)
    taken: Counter[str] = Counter()
    used_text: set[str] = set()
    out: list[ZeroShotPair] = []
    active = list(order)
    while active and len(out) < max_items:
        still: list[str] = []
        for spk in active:
            if len(out) >= max_items:
                break
            ref, targets = plans[spk]
            pair = None
            while pair is None and cursor[spk] < len(targets):
                row = targets[cursor[spk]]
                cursor[spk] += 1
                key = _text_key(row)
                if key in used_text:
                    continue
                synth_text, fid = _render(row["analysis"], style)
                used_text.add(key)
                ref_uid = _uid(ref)
                gid = row.get("game_id")
                pair = ZeroShotPair(
                    target_uid=_uid(row),
                    reference_uid=ref_uid,
                    speaker=spk,
                    source=source,
                    text=_text(row),
                    synth_text=synth_text,
                    frontend_id=fid,
                    target_duration_s=float(row.get("duration") or 0.0),
                    reference_duration_s=float(ref.get("duration") or 0.0),
                    game_id=None if gid is None else str(gid),
                    reference_text=_text(ref) or None,
                )
            if pair is not None:
                out.append(pair)
                taken[spk] += 1
            if taken[spk] < max_per_speaker and cursor[spk] < len(targets):
                still.append(spk)
        active = still
    return out


# --------------------------------------------------------------------------- eval set


def build_eval_set(
    pairs: Sequence[ZeroShotPair],
    *,
    name: str,
    version: str = "1",
    description: str = "",
    meta: Mapping[str, Any] | None = None,
) -> EvalSet:
    """One :class:`EvalItem` per pair; audio paths are relative to the output directory."""
    counters: Counter[str] = Counter()
    items: list[EvalItem] = []
    for p in pairs:
        slug = p.source.replace("/", "_")
        item_id = f"{slug}-{counters[slug]:04d}"
        counters[slug] += 1
        item_meta: dict[str, Any] = {
            "utterance_id": p.target_uid,
            "reference_uid": p.reference_uid,
            "frontend_id": p.frontend_id,
            "target_duration_s": p.target_duration_s,
            "reference_duration_s": p.reference_duration_s,
        }
        if p.game_id is not None:
            item_meta["game_id"] = p.game_id
        items.append(
            EvalItem(
                id=item_id,
                text=p.text,
                synth_text=p.synth_text,
                category="normal",
                subset=p.source,
                reference_audio=f"audio/ref/{item_id}.wav",
                reference_text=p.reference_text,
                speaker=p.speaker,
                source=p.source,
                target_audio=f"audio/target/{item_id}.wav",
                meta=item_meta,
            )
        )
    set_meta: dict[str, Any] = {
        "kind": "zeroshot_unseen_speaker",
        "audio": "VAE reconstruction of the stored latents (unscaled posterior mu)",
        "n_speakers": len({p.speaker for p in pairs}),
        "frontend_ids": sorted({p.frontend_id for p in pairs}),
    }
    set_meta.update(meta or {})
    sources = sorted({p.source for p in pairs})
    return EvalSet(
        name=name,
        version=version,
        items=tuple(items),
        description=description
        or (
            "Unseen-speaker zero-shot pairs (reference and target from the same speaker, "
            "different sentences) from the merged dataset; audio is VAE-reconstructed."
        ),
        license=" / ".join(LICENSES[s] for s in sources if s in LICENSES),
        meta=set_meta,
    )


# --------------------------------------------------------------------------- audio


def _write_wav(path: Path, wav: np.ndarray, sample_rate: int) -> None:
    from hojo_jp.eval.audio import save_audio

    tmp = path.with_name(path.stem + ".partial.wav")
    save_audio(tmp, wav, sample_rate)
    os.replace(tmp, path)


def materialize_audio(
    eval_set: EvalSet,
    *,
    latents: Callable[[str], np.ndarray],
    decode: Decoder,
    out_dir: Path,
) -> dict[str, Any]:
    """Decode target / reference latents to ``out_dir/<item.target_audio|reference_audio>``.

    Existing files are kept (resume). Each reference uid is decoded at most once per call.
    """
    out_dir = Path(out_dir)
    cache: dict[str, tuple[np.ndarray, int]] = {}
    stats: Counter[str] = Counter()
    seconds = 0.0
    sample_rates: set[int] = set()

    def get(uid: str, *, keep: bool) -> tuple[np.ndarray, int]:
        if uid in cache:
            return cache[uid]
        wav, sr = decode(np.asarray(latents(uid), dtype=np.float32))
        stats["decoded"] += 1
        res = (np.asarray(wav, dtype=np.float32).reshape(-1), int(sr))
        if keep:
            cache[uid] = res
        return res

    for item in eval_set.items:
        jobs = (
            (item.target_audio, str(item.meta["utterance_id"]), "target", False),
            (item.reference_audio, str(item.meta["reference_uid"]), "ref", True),
        )
        for rel, uid, kind, keep in jobs:
            if rel is None:
                raise ValueError(f"{item.id}: no {kind} audio path")
            path = out_dir / rel
            if path.is_file():
                stats[f"skipped_{kind}"] += 1
                continue
            wav, sr = get(uid, keep=keep)
            _write_wav(path, wav, sr)
            stats[f"written_{kind}"] += 1
            seconds += len(wav) / sr if sr > 0 else 0.0
            sample_rates.add(sr)
    return {
        "n_items": len(eval_set.items),
        "written_target": stats["written_target"],
        "written_ref": stats["written_ref"],
        "skipped_target": stats["skipped_target"],
        "skipped_ref": stats["skipped_ref"],
        "decoded": stats["decoded"],
        "written_seconds": round(seconds, 3),
        "sample_rates": sorted(sample_rates),
    }


def audio_complete(eval_set: EvalSet, out_dir: Path) -> bool:
    for item in eval_set.items:
        for rel in (item.target_audio, item.reference_audio):
            if rel is None or not (Path(out_dir) / rel).is_file():
                return False
    return True


def vae_decoder(package_dir: str, device: str = "cuda") -> Decoder:
    """Latent [T, 64] -> (waveform, sample_rate) with the official package's AudioVAE."""
    import torch

    from hojo_jp.eval.adapters import _common

    root = _common.repo_root()
    _common.ensure_sys_path(root)
    model = _common.load_hf_model(Path(package_dir), diffusion_steps=1, device="cpu")
    model.wav_encoder.to(torch.device(device))
    model.wav_encoder.eval()
    sample_rate = int(getattr(model.wav_encoder, "sample_rate", 24000))

    from utils.infer_qwtts_rvq import _decode_latents
    from utils.infer_qwtts_stream import _vae_fp32

    def decode(lat: np.ndarray) -> tuple[np.ndarray, int]:
        z = torch.from_numpy(np.ascontiguousarray(lat, dtype=np.float32))
        with torch.inference_mode(), _vae_fp32():
            wav = _decode_latents(model, z)
        return np.asarray(wav.numpy(), dtype=np.float32).reshape(-1), sample_rate

    return decode


# --------------------------------------------------------------------------- build


def _selection(source: str, speaker_mode: str, select_kw: Mapping[str, Any]) -> dict[str, Any]:
    import inspect

    params = inspect.signature(select_pairs).parameters
    unknown = (set(select_kw) - set(params)) | ({"rows", "embeddings", "source"} & set(select_kw))
    if unknown:
        raise TypeError(f"unknown selection arguments: {sorted(unknown)}")
    sel: dict[str, Any] = {
        k: p.default
        for k, p in params.items()
        if k not in ("rows", "embeddings") and p.default is not inspect.Parameter.empty
    }
    sel.update(select_kw)
    sel["source"] = source
    sel["speaker_mode"] = speaker_mode
    if speaker_mode != "embedding":
        sel.pop("cluster_threshold", None)
    prefixes = _as_prefixes(sel.get("game_ids"))
    sel["game_ids"] = None if prefixes is None else list(prefixes)
    return dict(json.loads(json.dumps(sel, sort_keys=True)))


def _read_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build(
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    source: str,
    vae_package: str | Path,
    device: str = "cuda",
    speaker_mode: str | None = None,
    force: bool = False,
    **select_kw: Any,
) -> Path:
    """Select, write ``eval_set.json`` / ``pairs.jsonl`` / ``build_info.json``, decode audio.

    An existing ``eval_set.json`` built with the same selection is reused (only missing
    audio is decoded); a different selection raises unless ``force``. Whenever a new
    ``eval_set.json`` is written, ``out_dir/audio`` is removed first (ids would point to
    different utterances).
    """
    from hojo_jp.data.pipeline.writer import ShardStoreReader
    from hojo_jp.eval.manifest import load_eval_set, save_eval_set

    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if speaker_mode is None:
        speaker_mode = "embedding" if source == "fleurs_ja" else "speaker_id"
    selection = _selection(source, speaker_mode, select_kw)
    es_path = out_dir / EVAL_SET_FILE
    info_path = out_dir / BUILD_INFO_FILE

    def decoder() -> Decoder:
        return vae_decoder(str(vae_package), device)

    if es_path.is_file() and not force:
        es = load_eval_set(es_path)
        stored = es.meta.get("selection")
        if stored != selection:
            raise ValueError(
                f"{es_path} was built with a different selection; pass force=True (--force).\n"
                f"stored: {stored}\nrequested: {selection}"
            )
        if not audio_complete(es, out_dir):
            reader = ShardStoreReader(data_dir / "latents")
            summary = materialize_audio(es, latents=reader.read, decode=decoder(), out_dir=out_dir)
            if info_path.is_file():
                old_info = _read_json(info_path)
                old_info["audio"] = summary
                _write_json(info_path, old_info)
        return es_path

    from hojo_jp.train.datasets import load_pipeline_rows

    rows = load_pipeline_rows(data_dir)
    latents = ShardStoreReader(data_dir / "latents")
    with_latent = [r for r in rows if _uid(r) in latents]
    sel_kw = {k: v for k, v in selection.items() if k not in ("source", "speaker_mode")}
    cand = eligible_rows(
        with_latent, source=source, split=selection["split"], game_ids=selection["game_ids"]
    )
    embeddings: dict[str, np.ndarray] | None = None
    cluster_info: dict[str, Any] | None = None
    if speaker_mode == "embedding":
        spk_store = ShardStoreReader(data_dir / "speaker")
        embeddings = {
            _uid(r): spk_store.read(_uid(r)).reshape(-1) for r in cand if _uid(r) in spk_store
        }
        labels = cluster_embeddings(embeddings, float(selection["cluster_threshold"]))
        sizes = Counter(Counter(labels.values()).values())
        cluster_info = {
            "n_embeddings": len(embeddings),
            "n_missing_embedding": len(cand) - len(embeddings),
            "n_clusters": len(set(labels.values())),
            "n_clusters_ge2": sum(n for size, n in sizes.items() if size >= 2),
            "size_histogram": {str(k): v for k, v in sorted(sizes.items())},
        }
    pairs = select_pairs(
        with_latent, source=source, speaker_mode=speaker_mode, embeddings=embeddings, **sel_kw
    )
    if not pairs:
        raise ValueError(f"no pairs for source={source!r} with {selection}")
    es = build_eval_set(
        pairs, name=f"zeroshot_{source}", meta={"selection": selection, "source": source}
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / "audio", ignore_errors=True)
    save_eval_set(es, es_path)
    with (out_dir / PAIRS_FILE).open("w", encoding="utf-8") as fh:
        for item, p in zip(es.items, pairs, strict=True):
            fh.write(json.dumps({"id": item.id, **asdict(p)}, ensure_ascii=False) + "\n")
    per_speaker = Counter(p.speaker for p in pairs)
    info: dict[str, Any] = {
        "data_dir": str(data_dir),
        "source": source,
        "split": selection["split"],
        "speaker_mode": speaker_mode,
        "n_items": len(pairs),
        "n_speakers": len(per_speaker),
        "n_references": len({p.reference_uid for p in pairs}),
        "items_per_speaker": dict(sorted(Counter(per_speaker.values()).items())),
        "per_game": dict(sorted(Counter(p.game_id for p in pairs if p.game_id).items())),
        "frontend_ids": sorted({p.frontend_id for p in pairs}),
        "n_rows": len(rows),
        "n_rows_without_latent": len(rows) - len(with_latent),
        "n_candidate_rows": len(cand),
        "target_seconds": round(sum(p.target_duration_s for p in pairs), 3),
        "content_sha256": es.content_sha256(),
        "selection": selection,
    }
    if cluster_info is not None:
        info["clusters"] = cluster_info
    _write_json(info_path, info)
    info["audio"] = materialize_audio(es, latents=latents.read, decode=decoder(), out_dir=out_dir)
    _write_json(info_path, info)
    return es_path


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Build an unseen-speaker zero-shot eval set (VAE-decoded audio) "
        "from the merged dataset."
    )
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--source", required=True, help="fleurs_ja, gol, ...")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--vae-package", required=True, help="official HF package directory")
    p.add_argument("--split", default="test")
    p.add_argument("--max-items", type=int, default=300)
    p.add_argument("--max-per-speaker", type=int, default=4)
    p.add_argument("--min-ref-s", type=float, default=2.0)
    p.add_argument("--max-ref-s", type=float, default=10.0)
    p.add_argument("--min-target-s", type=float, default=1.0)
    p.add_argument("--max-target-s", type=float, default=15.0)
    p.add_argument("--speaker-mode", choices=SPEAKER_MODES, default=None)
    p.add_argument("--cluster-threshold", type=float, default=0.75)
    p.add_argument("--game-ids", nargs="+", default=None, help="game_id prefixes")
    p.add_argument("--style", default="D")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="rebuild even if eval_set.json exists")
    a = p.parse_args(argv)
    path = build(
        a.data_dir,
        a.out_dir,
        source=a.source,
        vae_package=a.vae_package,
        device=a.device,
        speaker_mode=a.speaker_mode,
        force=a.force,
        split=a.split,
        max_items=a.max_items,
        max_per_speaker=a.max_per_speaker,
        min_ref_s=a.min_ref_s,
        max_ref_s=a.max_ref_s,
        min_target_s=a.min_target_s,
        max_target_s=a.max_target_s,
        cluster_threshold=a.cluster_threshold,
        game_ids=a.game_ids,
        style=a.style,
        seed=a.seed,
    )
    info_path = path.parent / BUILD_INFO_FILE
    info = _read_json(info_path) if info_path.is_file() else {}
    keys = ("n_items", "n_speakers", "split", "speaker_mode", "frontend_ids", "audio")
    print(f"wrote {path}: " + json.dumps({k: info.get(k) for k in keys}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
