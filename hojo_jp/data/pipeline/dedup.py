"""Post-write deduplication of utterances (runs once over the metadata of every shard).

Input is the in-memory list of :class:`UtteranceRecord` (one per written utterance), the
ECAPA speaker embeddings ``[N, 256]`` in the same order and, optionally, latent
fingerprints ``[N, D]`` (time mean / std of the VAE latent, made by the writer).
The result (:class:`DedupResult`) says which keys to keep and, for each dropped key,
why and which kept key it duplicates. It is JSON-friendly (:meth:`DedupResult.to_json`)
so it can go straight into the manifest.

Three passes, in this order (each pass only sees the survivors of the previous one):

1. ``audio_exact``: identical ``audio_sha256`` (sha256 of the 24 kHz PCM16 waveform).
2. ``audio_near``: the same clip stored twice with a different encoding, gain, resampling
   or a few ms of trimming (typically the same game shipped in two datasets, so the two
   copies usually have *different* ``source`` and ``speaker_key``). See
   :func:`find_near_duplicate_pairs` for the criterion and why ECAPA alone is not enough.
   When the two copies carry different transcripts (gol: the game script, moe: an
   anime-whisper transcript), ``near_text_fields`` lets the text match go through the ASR
   text and the reading as well (``("text", "asr_text", "reading")``).
3. ``text_cap`` (off by default): at most ``max_per_text`` utterances per normalized text.
   By default every utterance is kept; utterances that share a normalized text form a
   "text group" that the split stage keeps on one side of the train/eval border.

Which copy survives is deterministic and independent of the input order: higher
``quality`` first (records without a quality come last), then the smaller ``key``.
"""

from __future__ import annotations

import bisect
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "DROP_AUDIO_EXACT",
    "DROP_AUDIO_NEAR",
    "DROP_TEXT_CAP",
    "DedupConfig",
    "DedupResult",
    "UtteranceRecord",
    "deduplicate",
    "find_near_duplicate_pairs",
    "match_keys",
    "normalize_reading",
    "normalize_text",
    "priority_order",
    "text_groups",
    "unit_rows",
]

DROP_AUDIO_EXACT = "audio_exact"
DROP_AUDIO_NEAR = "audio_near"
DROP_TEXT_CAP = "text_cap"

_NORM_EPS = 1e-12


@dataclass(frozen=True)
class UtteranceRecord:
    """Metadata of one written utterance, as read back from the shard record files."""

    key: str
    """``"<source>:<utt_id>"`` (globally unique)."""
    source: str
    speaker_key: str
    """Dataset speaker key (``"<source>/..."``). Not a voice id: one voice actor playing two
    characters has two keys, and a generic label may hold several voices."""
    text: str
    """Original text (kanji/kana)."""
    reading: str | None
    duration: float
    """Seconds."""
    audio_sha256: str
    """sha256 of the waveform as 24 kHz PCM16 (computed by the writer). Empty = unknown."""
    shard: int
    quality: float | None = None
    """Optional quality score (higher is better, e.g. a MOS prediction). Used only to
    choose which copy of a duplicate survives."""
    asr_text: str | None = None
    """ASR transcript of the stored audio (pipeline ``asr`` stage), if any."""


# ---------------------------------------------------------------- text normalization


def normalize_text(text: str) -> str:
    """Normalize text for duplicate / leakage comparison.

    NFKC, then case-folding, then every character whose Unicode category is
    punctuation (``P*``), symbol (``S*``), separator / whitespace (``Z*``) or
    control / format (``C*``) is removed. Letters, digits and marks stay, so the long
    vowel mark ``ー`` (category ``Lm``) is kept: ``ビール`` and ``ビル`` stay different.

    Examples: ``"Ｈｅｌｌｏ、 世界！" -> "hello世界"``, ``"「はい……」" -> "はい"``,
    ``"♪ラララ～" -> "ラララ"``. A text made only of symbols becomes ``""``; empty
    normalized texts are never grouped with each other.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in folded if unicodedata.category(ch)[0] not in "PSZC")


_KATA_TO_HIRA = {code: code - 0x60 for code in range(0x30A1, 0x30F7)}


def normalize_reading(reading: str) -> str:
    """:func:`normalize_text` plus katakana -> hiragana (readings come in either script)."""
    return normalize_text(reading).translate(_KATA_TO_HIRA)


NEAR_TEXT_FIELDS = ("text", "asr_text", "reading")


def match_keys(record: UtteranceRecord, fields: Sequence[str] = ("text",)) -> set[str]:
    """Bucket keys used to find near-duplicate candidates of ``record``.

    ``text`` and ``asr_text`` share one namespace (so a script line of one copy matches the
    ASR transcript of the other); ``reading`` has its own (kana, :func:`normalize_reading`).
    Empty keys are left out.
    """
    keys: set[str] = set()
    for name in fields:
        if name not in NEAR_TEXT_FIELDS:
            raise ValueError(f"unknown near_text_fields entry {name!r} (use {NEAR_TEXT_FIELDS})")
        value = getattr(record, name)
        if not value:
            continue
        if name == "reading":
            norm = normalize_reading(value)
            if norm:
                keys.add("r\x00" + norm)
        else:
            norm = normalize_text(value)
            if norm:
                keys.add("t\x00" + norm)
    return keys


def text_groups(records: Sequence[UtteranceRecord], *, min_size: int = 2) -> dict[str, list[str]]:
    """``normalized text -> sorted keys`` for texts shared by at least ``min_size`` records.

    Empty normalized texts are skipped. The result is sorted by text (deterministic).
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for record in records:
        norm = normalize_text(record.text)
        if norm:
            groups[norm].append(record.key)
    return {t: sorted(keys) for t, keys in sorted(groups.items()) if len(keys) >= min_size}


# ---------------------------------------------------------------- helpers


def priority_order(records: Sequence[UtteranceRecord]) -> list[int]:
    """Indices of ``records`` from the most to the least preferred copy.

    Higher ``quality`` first (``None``/NaN last), ties broken by ``key`` ascending.
    """

    def sort_key(index: int) -> tuple[int, float, str]:
        record = records[index]
        q = record.quality
        if q is None or not np.isfinite(q):
            return (1, 0.0, record.key)
        return (0, -float(q), record.key)

    return sorted(range(len(records)), key=sort_key)


def unit_rows(matrix: np.ndarray, n_rows: int, name: str) -> np.ndarray:
    """Validate ``[n_rows, D]`` and L2-normalize rows (float32).

    Rows that are zero or not finite become all-zero, so their cosine with anything is 0
    and they never match.
    """
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != n_rows:
        raise ValueError(f"{name} must have shape [{n_rows}, D], got {tuple(array.shape)}")
    finite = np.isfinite(array).all(axis=1)
    safe = np.where(finite[:, None], array, 0.0).astype(np.float32)
    norms = np.linalg.norm(safe, axis=1)
    ok = finite & (norms > _NORM_EPS)
    out = np.zeros_like(safe)
    out[ok] = safe[ok] / norms[ok, None]
    return out


def _check_unique_keys(records: Sequence[UtteranceRecord]) -> None:
    seen: set[str] = set()
    for record in records:
        if record.key in seen:
            raise ValueError(f"duplicate record key: {record.key!r}")
        seen.add(record.key)


# ---------------------------------------------------------------- config / result


@dataclass(frozen=True)
class DedupConfig:
    """Thresholds of :func:`deduplicate`. Defaults are conservative (few false drops).

    Near duplicates need **all** of: same non-empty normalized text (at least
    ``near_min_text_chars`` characters), duration difference within
    ``max(near_max_duration_diff_sec, near_max_duration_diff_ratio * longer)``, speaker
    cosine ``>= near_min_speaker_cos`` and, when fingerprints are given, fingerprint
    cosine ``>= near_min_fingerprint_cos``.
    """

    exact_audio: bool = True
    near_audio: bool = True
    near_max_duration_diff_sec: float = 0.15
    """Absolute tolerance. Covers re-trimmed leading/trailing silence of a copy."""
    near_max_duration_diff_ratio: float = 0.03
    """Relative tolerance (of the longer clip). Covers tempo drift of resampled copies."""
    near_min_speaker_cos: float = 0.95
    """Re-encodes of one clip give ECAPA cosine ~0.98-1.0. Different takes of one speaker
    are typically 0.6-0.9, so 0.95 rarely fires on them even with the same text."""
    near_min_fingerprint_cos: float = 0.98
    """Fingerprints describe content + channel; copies of one clip are nearly identical."""
    near_min_text_chars: int = 1
    max_per_text: int | None = None
    """``None`` keeps every utterance of a text (they form a text group for the split)."""
    near_text_fields: tuple[str, ...] = ("text",)
    """Which texts may match for ``audio_near`` (any shared key is enough; see
    :func:`match_keys`). ``("text", "asr_text", "reading")`` catches copies whose
    transcripts come from different sources (gol script vs. moe ASR)."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "near_text_fields", tuple(self.near_text_fields))
        if not self.near_text_fields:
            raise ValueError("near_text_fields must not be empty")
        for name in self.near_text_fields:
            if name not in NEAR_TEXT_FIELDS:
                raise ValueError(f"near_text_fields: unknown field {name!r}")
        if self.max_per_text is not None and self.max_per_text < 1:
            raise ValueError("max_per_text must be >= 1 or None")
        if self.near_max_duration_diff_sec < 0 or not 0 <= self.near_max_duration_diff_ratio < 1:
            raise ValueError("duration tolerances must be >= 0 (ratio < 1)")
        for name in ("near_min_speaker_cos", "near_min_fingerprint_cos"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")


@dataclass
class DedupResult:
    keep: set[str]
    dropped: dict[str, tuple[str, str]]
    """``key -> (reason, duplicate_of)``. ``duplicate_of`` is always a kept key."""
    stats: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "keep": sorted(self.keep),
            "dropped": {
                k: {"reason": reason, "duplicate_of": dup}
                for k, (reason, dup) in sorted(self.dropped.items())
            },
            "stats": dict(self.stats),
        }


# ---------------------------------------------------------------- near duplicates


def find_near_duplicate_pairs(
    records: Sequence[UtteranceRecord],
    speaker_units: np.ndarray,
    fingerprint_units: np.ndarray | None,
    config: DedupConfig,
    candidates: Sequence[int] | None = None,
) -> list[tuple[int, int]]:
    """Pairs ``(i, j)`` (``i < j``, record indices) that are near-duplicate audio.

    Why this criterion: an ECAPA embedding is built to be the *same* for every utterance
    of a speaker and to ignore what is said, so a high cosine alone means "same voice",
    not "same clip" (two different lines of one character easily reach 0.9). A copy of one
    clip must also say the same thing and last about as long, so the pair must

    * share a normalized text key (exact bucket key, :func:`match_keys` over
      ``config.near_text_fields``; differently transcribed copies are missed unless the ASR
      text or the reading also matches, which is the safe direction),
    * differ in duration by at most ``max(abs_tol, ratio * longer)``,
    * have speaker cosine ``>= near_min_speaker_cos`` (0.95, above typical same-speaker
      different-take values), and
    * when latent fingerprints exist, fingerprint cosine ``>= near_min_fingerprint_cos``.

    The speaker key is *not* required to match: the typical copy comes from another
    dataset with another key.

    Scaling: records are bucketed by normalized text (a hash map, O(N)), each bucket is
    sorted by duration and only pairs inside the duration window are compared (bisect),
    so the cost is ``sum over buckets of (bucket size x window size) x D``, never N^2.
    Frequent short lines (``はい``) form the largest buckets; their durations spread, so
    the window stays a small fraction of the bucket.
    """
    pool = range(len(records)) if candidates is None else candidates
    buckets: dict[str, list[int]] = defaultdict(list)
    min_chars = max(1, config.near_min_text_chars)
    for index in pool:
        for key in match_keys(records[index], config.near_text_fields):
            if len(key) - 2 >= min_chars:
                buckets[key].append(index)

    abs_tol = config.near_max_duration_diff_sec
    ratio = config.near_max_duration_diff_ratio
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda i: (records[i].duration, records[i].key))
        durations = [float(records[i].duration) for i in members]
        idx = np.asarray(members, dtype=np.int64)
        dur = np.asarray(durations, dtype=np.float64)
        for pos in range(len(members) - 1):
            d0 = durations[pos]
            # Sorted ascending, so the longer clip is the later one: d1 - d0 <= max(abs,
            # ratio * d1)  <=>  d1 <= max(d0 + abs, d0 / (1 - ratio)).
            upper = max(d0 + abs_tol, d0 / (1.0 - ratio))
            hi = bisect.bisect_right(durations, upper, lo=pos + 1)
            if hi <= pos + 1:
                continue
            others = idx[pos + 1 : hi]
            allowed = np.maximum(abs_tol, ratio * dur[pos + 1 : hi])
            ok = (dur[pos + 1 : hi] - d0) <= allowed + 1e-9
            ok &= speaker_units[others] @ speaker_units[members[pos]] >= config.near_min_speaker_cos
            if fingerprint_units is not None:
                fp = fingerprint_units[others] @ fingerprint_units[members[pos]]
                ok &= fp >= config.near_min_fingerprint_cos
            for other in others[ok].tolist():
                a, b = members[pos], int(other)
                pair = (a, b) if a < b else (b, a)
                if pair not in seen:  # one pair can share several keys
                    seen.add(pair)
                    pairs.append(pair)
    return pairs


# ---------------------------------------------------------------- main entry


def deduplicate(
    records: Sequence[UtteranceRecord],
    speaker_embeddings: np.ndarray,
    latent_fingerprints: np.ndarray | None = None,
    config: DedupConfig | None = None,
) -> DedupResult:
    """Decide which utterances to keep. See the module docstring for the passes.

    Args:
        records: every written utterance (keys must be unique).
        speaker_embeddings: ``[N, D]`` (ECAPA, ``D = 256``), rows in ``records`` order.
        latent_fingerprints: optional ``[N, D']`` in the same order.
        config: thresholds (:class:`DedupConfig`).

    Returns:
        :class:`DedupResult`. Independent of the order of ``records`` (as long as the
        embedding rows are permuted the same way).
    """
    cfg = config or DedupConfig()
    n = len(records)
    _check_unique_keys(records)
    speaker_units = unit_rows(speaker_embeddings, n, "speaker_embeddings")
    fingerprint_units = (
        None
        if latent_fingerprints is None
        else unit_rows(latent_fingerprints, n, "latent_fingerprints")
    )

    order = priority_order(records)
    rank = np.empty(n, dtype=np.int64)
    rank[np.asarray(order, dtype=np.int64)] = np.arange(n, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    dropped: dict[str, tuple[str, str]] = {}

    # 1. exact audio
    if cfg.exact_audio:
        first_of_hash: dict[str, int] = {}
        for i in order:
            digest = records[i].audio_sha256
            if not digest:
                continue
            first = first_of_hash.setdefault(digest, i)
            if first != i:
                alive[i] = False
                dropped[records[i].key] = (DROP_AUDIO_EXACT, records[first].key)

    # 2. near audio (greedy in priority order: a record is dropped only if it directly
    #    matches an already kept record, so duplicate_of never points into a chain)
    if cfg.near_audio and n > 1:
        survivors = [i for i in range(n) if alive[i]]
        neighbours: dict[int, list[int]] = defaultdict(list)
        for a, b in find_near_duplicate_pairs(
            records, speaker_units, fingerprint_units, cfg, survivors
        ):
            neighbours[a].append(b)
            neighbours[b].append(a)
        kept = np.zeros(n, dtype=bool)
        for i in order:
            if not alive[i]:
                continue
            matches = [j for j in neighbours.get(i, ()) if kept[j]]
            if matches:
                best = min(matches, key=lambda j: rank[j])
                alive[i] = False
                dropped[records[i].key] = (DROP_AUDIO_NEAR, records[best].key)
            else:
                kept[i] = True

    # 3. text cap / text groups
    by_text: dict[str, list[int]] = defaultdict(list)
    for i in order:
        if alive[i]:
            norm = normalize_text(records[i].text)
            if norm:
                by_text[norm].append(i)
    if cfg.max_per_text is not None:
        for members in by_text.values():
            for i in members[cfg.max_per_text :]:
                alive[i] = False
                dropped[records[i].key] = (DROP_TEXT_CAP, records[members[0]].key)
    group_sizes = [sum(1 for i in m if alive[i]) for m in by_text.values()]

    keep = {records[i].key for i in range(n) if alive[i]}
    source_of = {r.key: r.source for r in records}
    reasons = [reason for reason, _ in dropped.values()]
    stats = {
        "input": n,
        "kept": len(keep),
        "dropped": len(dropped),
        DROP_AUDIO_EXACT: reasons.count(DROP_AUDIO_EXACT),
        DROP_AUDIO_NEAR: reasons.count(DROP_AUDIO_NEAR),
        DROP_TEXT_CAP: reasons.count(DROP_TEXT_CAP),
        "cross_source": sum(1 for k, (_, dup) in dropped.items() if source_of[k] != source_of[dup]),
        "text_groups": sum(1 for s in group_sizes if s >= 2),
        "utterances_in_text_groups": sum(s for s in group_sizes if s >= 2),
    }
    return DedupResult(keep=keep, dropped=dropped, stats=stats)
