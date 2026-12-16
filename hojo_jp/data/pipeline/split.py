"""Speaker clustering, train/val/test split and leakage checks (post-write, whole corpus).

Why cluster at all: ``speaker_key`` is a dataset label, not a voice. One voice actor who
plays two characters has two keys (often in two datasets), so a key-disjoint split still
puts the same voice in train and test. We therefore

1. summarize every ``speaker_key`` by a robust centroid of its ECAPA embeddings
   (:func:`build_speaker_profiles`),
2. cluster the centroids at two granularities (:func:`cluster_speakers`):

   * ``voice_cluster`` (complete linkage, fine): every pair inside a cluster has
     cosine >= ``voice_threshold``. Used to build reference/target pairs, where mixing two
     voices would teach "speak as this reference" with a different voice.
   * ``split_group`` (single linkage, coarse): any chain of similar keys is one group.
     Used as the split unit, where splitting one voice across groups leaks it.

   The two needs point in opposite directions, so both are returned (CuteTTS-jp R-014 /
   D-027). Every voice cluster lies inside one split group.
3. assign whole split groups to train/val/test by a seeded hash order, filling the eval
   splits up to their *duration* targets (:func:`assign_splits`), then remove utterances
   whose normalized text crosses splits,
4. verify the result (:func:`check_leakage`).

Default thresholds: 0.92 for both granularities. CuteTTS-jp calibrated 0.92 on real
gol/moe data (P1d: zero leakage; a gol/moe cross-dataset voice at cos 0.93 was caught);
their first default 0.70 collapsed 62 of 77 speakers into one cluster
(``docs/research/cutetts-jp-review.md`` section 2.6). Re-check on our data with
:meth:`SpeakerClusters.summary` and :func:`check_leakage`.

Portions of this module (profile centroid + dispersion, union-find single linkage over
blocked similarities, complete-linkage agglomeration, ``vc:``/``sg:`` ids, hashed split
assignment, cross-split similarity) are adapted from CuteTTS-jp
``src/cutetts/training/voice_clusters.py`` (Copyright 2026 ayutaz, Apache License 2.0).
Changes: torch block computation, complete linkage run per single-linkage component with
nearest-neighbour caching (so tens of thousands of keys fit), trimmed centroids,
hash-based (order-independent) sampling, and duration-targeted split filling.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from hojo_jp.data.pipeline.dedup import UtteranceRecord, normalize_text, unit_rows

__all__ = [
    "DEFAULT_BLOCK_ROWS",
    "DEFAULT_MAX_COMPONENT_SIZE",
    "DEFAULT_MAX_SAMPLES_PER_SPEAKER",
    "DEFAULT_RATIOS",
    "DEFAULT_SPLIT_THRESHOLD",
    "DEFAULT_TRIM_FRACTION",
    "DEFAULT_VOICE_THRESHOLD",
    "EXCLUDE_TEXT_LEAK",
    "SPLIT_GROUP_PREFIX",
    "TEXT_LEAK_POLICIES",
    "VOICE_CLUSTER_PREFIX",
    "LeakageReport",
    "SpeakerClusters",
    "SpeakerProfile",
    "SplitResult",
    "assign_splits",
    "build_speaker_profiles",
    "check_leakage",
    "cluster_speakers",
    "merge_split_groups",
    "split_group_of",
]

DEFAULT_VOICE_THRESHOLD = 0.92
DEFAULT_SPLIT_THRESHOLD = 0.92
DEFAULT_MAX_SAMPLES_PER_SPEAKER = 64
DEFAULT_TRIM_FRACTION = 0.2
DEFAULT_BLOCK_ROWS = 4096
"""Rows per similarity block: 4096 x 50,000 x 4 B = 0.8 GB at most per block."""
DEFAULT_MAX_COMPONENT_SIZE = 20_000
"""Complete linkage holds an [m, m] float32 matrix per component (20,000 -> 1.6 GB)."""
DEFAULT_RATIOS: dict[str, float] = {"train": 0.98, "val": 0.01, "test": 0.01}

VOICE_CLUSTER_PREFIX = "vc:"
SPLIT_GROUP_PREFIX = "sg:"
EXCLUDE_TEXT_LEAK = "text_leak"
TEXT_LEAK_POLICIES = ("drop_train", "drop_eval")

_NORM_EPS = 1e-12


def _hash64(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{int(seed)}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _normalize(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= _NORM_EPS:
        return None
    return vector / norm


# ================================================================ profiles


@dataclass(frozen=True)
class SpeakerProfile:
    """Voice summary of one ``speaker_key``."""

    speaker_key: str
    centroid: np.ndarray
    """L2-normalized trimmed-mean embedding ``[D]`` (float32)."""
    n_utterances: int
    """Records of this key (including those without a usable embedding)."""
    n_samples: int
    """Embeddings actually used (<= ``max_samples_per_speaker``)."""
    dispersion: float
    """``1 - mean cos(sample, centroid)`` over the used samples. Large values suggest a
    generic label holding several voices."""

    def to_json(self) -> dict[str, Any]:
        return {
            "speaker_key": self.speaker_key,
            "n_utterances": self.n_utterances,
            "n_samples": self.n_samples,
            "dispersion": self.dispersion,
        }


def build_speaker_profiles(
    records: Sequence[UtteranceRecord],
    speaker_embeddings: np.ndarray,
    *,
    max_samples_per_speaker: int = DEFAULT_MAX_SAMPLES_PER_SPEAKER,
    trim_fraction: float = DEFAULT_TRIM_FRACTION,
    seed: int = 0,
) -> dict[str, SpeakerProfile]:
    """``speaker_key -> SpeakerProfile``.

    Each key uses at most ``max_samples_per_speaker`` embeddings, chosen by the smallest
    ``sha256(seed:key)`` (deterministic and independent of the input order). The centroid
    is the mean of the unit embeddings; with 5+ samples the ``trim_fraction`` samples
    farthest from it (mislabelled lines, shouts, noise) are dropped and the mean is
    recomputed. Keys without any finite non-zero embedding get no profile.
    """
    if max_samples_per_speaker < 1:
        raise ValueError("max_samples_per_speaker must be >= 1")
    if not 0.0 <= trim_fraction < 1.0:
        raise ValueError("trim_fraction must be in [0, 1)")
    units = unit_rows(speaker_embeddings, len(records), "speaker_embeddings")
    valid = np.any(units != 0.0, axis=1)

    by_speaker: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_speaker[record.speaker_key].append(index)

    profiles: dict[str, SpeakerProfile] = {}
    for speaker in sorted(by_speaker):
        indices = by_speaker[speaker]
        usable = [i for i in indices if valid[i]]
        if not usable:
            continue
        if len(usable) > max_samples_per_speaker:
            usable.sort(key=lambda i: (_hash64(seed, records[i].key), records[i].key))
            usable = usable[:max_samples_per_speaker]
        usable.sort(key=lambda i: records[i].key)  # fixed summation order
        vectors = units[usable].astype(np.float64)
        centroid = _normalize(vectors.mean(axis=0))
        if centroid is None:
            continue
        if trim_fraction > 0.0 and len(usable) >= 5:
            cos = vectors @ centroid
            n_keep = max(1, math.ceil((1.0 - trim_fraction) * len(usable)))
            keep = np.argsort(-cos, kind="stable")[:n_keep]
            trimmed = _normalize(vectors[keep].mean(axis=0))
            if trimmed is not None:
                centroid = trimmed
        profiles[speaker] = SpeakerProfile(
            speaker_key=speaker,
            centroid=centroid.astype(np.float32),
            n_utterances=len(indices),
            n_samples=len(usable),
            dispersion=float(1.0 - float(np.mean(vectors @ centroid))),
        )
    return profiles


# ================================================================ clustering


class _UnionFind:
    """Path compression + union by size (from CuteTTS-jp)."""

    __slots__ = ("parent", "size")

    def __init__(self, count: int) -> None:
        self.parent = list(range(count))
        self.size = [1] * count

    def find(self, node: int) -> int:
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != root:
            self.parent[node], node = root, self.parent[node]
        return root

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]

    def components(self) -> list[list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        for node in range(len(self.parent)):
            groups[self.find(node)].append(node)
        return list(groups.values())


def _device(device: str | torch.device | None) -> torch.device:
    return torch.device(device) if device is not None else torch.device("cpu")


def _similar_pairs(
    matrix: np.ndarray, threshold: float, block_rows: int, device: str | torch.device | None
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield ``(rows, cols, cos)`` with ``rows < cols`` and ``cos >= threshold``.

    Computes the upper triangle block by block (``block_rows x (N - start)``), so the
    ``[N, N]`` matrix never exists. Runs on ``device`` (CPU by default, CUDA if given).
    """
    if block_rows < 1:
        raise ValueError("block_rows must be >= 1")
    tensor = torch.from_numpy(np.ascontiguousarray(matrix, dtype=np.float32)).to(_device(device))
    count = int(tensor.shape[0])
    for start in range(0, count, block_rows):
        stop = min(start + block_rows, count)
        block = tensor[start:stop] @ tensor[start:].T
        rows, cols = torch.nonzero(block >= threshold, as_tuple=True)
        upper = cols > rows  # column offset is `start` too, so this is col_abs > row_abs
        rows, cols = rows[upper], cols[upper]
        values = block[rows, cols]
        yield (
            (rows + start).cpu().numpy(),
            (cols + start).cpu().numpy(),
            values.cpu().numpy(),
        )


def _complete_linkage(matrix: np.ndarray, threshold: float) -> list[list[int]]:
    """Complete-linkage agglomeration of unit rows; returns groups of row indices.

    Adapted from CuteTTS-jp ``_agglomerative_groups`` (Lance-Williams update
    ``sim(A u B, X) = min(sim(A, X), sim(B, X))``) with a cached best neighbour per row,
    so each merge costs O(m) plus a re-scan of the rows whose best neighbour changed,
    instead of an O(m^2) argmax.
    """
    count = matrix.shape[0]
    if count == 1:
        return [[0]]
    sim = np.clip(matrix @ matrix.T, -1.0, 1.0).astype(np.float32)
    sim = (sim + sim.T) * 0.5
    np.fill_diagonal(sim, -np.inf)
    best = sim.max(axis=1)
    arg = sim.argmax(axis=1)
    groups: list[list[int]] = [[i] for i in range(count)]
    while True:
        left = int(np.argmax(best))
        if not np.isfinite(best[left]) or best[left] < threshold:
            break
        right = int(arg[left])
        merged = np.minimum(sim[left], sim[right])
        merged[left] = -np.inf
        merged[right] = -np.inf
        sim[right, :] = -np.inf
        sim[:, right] = -np.inf
        sim[left, :] = merged
        sim[:, left] = merged
        groups[left].extend(groups[right])
        groups[right] = []
        best[right] = -np.inf
        best[left] = merged.max()
        arg[left] = int(merged.argmax())
        # Similarities only decrease under complete linkage, so only rows whose cached
        # best neighbour was one of the merged clusters need a re-scan.
        stale = np.nonzero((arg == left) | (arg == right))[0]
        for row in stale.tolist():
            if row == left or not np.isfinite(best[row]):
                continue
            best[row] = sim[row].max()
            arg[row] = int(sim[row].argmax())
    return [g for g in groups if g]


@dataclass
class SpeakerClusters:
    """Result of :func:`cluster_speakers` (both granularities)."""

    voice_cluster: dict[str, str]
    """``speaker_key -> "vc:<smallest key>"`` (complete linkage, for reference/target pairs)."""
    split_group: dict[str, str]
    """``speaker_key -> "sg:<smallest key>"`` (single linkage, the split unit)."""
    voice_threshold: float
    split_threshold: float

    def summary(self) -> dict[str, Any]:
        def sizes(mapping: Mapping[str, str]) -> dict[str, list[str]]:
            members: dict[str, list[str]] = defaultdict(list)
            for spk in sorted(mapping):
                members[mapping[spk]].append(spk)
            return members

        out: dict[str, Any] = {"speakers": len(self.voice_cluster)}
        for name, mapping in (
            ("voice_clusters", self.voice_cluster),
            ("split_groups", self.split_group),
        ):
            members = sizes(mapping)
            largest_size = max((len(m) for m in members.values()), default=0)
            out[name] = len(members)
            out[f"{name}_multi_speaker"] = sum(1 for m in members.values() if len(m) >= 2)
            out[f"{name}_largest_size"] = largest_size
            out[f"{name}_largest_id"] = min(
                (cid for cid, m in members.items() if len(m) == largest_size), default=None
            )
            out[f"{name}_cross_source"] = sum(
                1 for m in members.values() if len({s.split("/", 1)[0] for s in m}) >= 2
            )
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "voice_threshold": self.voice_threshold,
            "split_threshold": self.split_threshold,
            "voice_cluster": dict(sorted(self.voice_cluster.items())),
            "split_group": dict(sorted(self.split_group.items())),
            "summary": self.summary(),
        }


def cluster_speakers(
    profiles: Mapping[str, SpeakerProfile],
    *,
    voice_threshold: float = DEFAULT_VOICE_THRESHOLD,
    split_threshold: float = DEFAULT_SPLIT_THRESHOLD,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    device: str | torch.device | None = None,
    max_component_size: int = DEFAULT_MAX_COMPONENT_SIZE,
) -> SpeakerClusters:
    """Cluster speaker keys by centroid cosine, at two granularities.

    Steps:

    1. One blocked pass (torch, ``block_rows`` rows at a time) finds every centroid pair
       with cosine >= ``min(voice_threshold, split_threshold)``; union-find turns them
       into single-linkage components. Keys from different sources merge freely.
    2. A complete-linkage cluster at ``t`` is connected at ``t``, so it lies inside one
       single-linkage component at ``t``: complete linkage runs per component only
       (components larger than ``max_component_size`` raise; raise the threshold).
    3. Voice clusters are also merged into the split union-find, so every voice cluster
       sits in one split group even if ``split_threshold > voice_threshold``.

    Ids are ``"vc:"`` / ``"sg:"`` + the smallest ``speaker_key`` of the group, so they do
    not depend on the input order. Keys without a profile are absent; use
    :func:`split_group_of` to give them their own group.
    """
    for name, value in (("voice_threshold", voice_threshold), ("split_threshold", split_threshold)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    speakers = sorted(profiles)
    count = len(speakers)
    if count == 0:
        return SpeakerClusters({}, {}, voice_threshold, split_threshold)
    matrix = np.stack(
        [np.asarray(profiles[s].centroid, dtype=np.float32).reshape(-1) for s in speakers]
    )

    split_uf = _UnionFind(count)
    voice_uf = _UnionFind(count)
    low = min(voice_threshold, split_threshold)
    for rows, cols, values in _similar_pairs(matrix, low, block_rows, device):
        for row, col, value in zip(rows.tolist(), cols.tolist(), values.tolist(), strict=True):
            if value >= split_threshold:
                split_uf.union(row, col)
            if value >= voice_threshold:
                voice_uf.union(row, col)

    voice_groups: list[list[int]] = []
    for component in voice_uf.components():
        if len(component) == 1:
            voice_groups.append(component)
            continue
        if len(component) > max_component_size:
            raise ValueError(
                f"a single-linkage component has {len(component)} speakers "
                f"(> max_component_size={max_component_size}); complete linkage would need "
                f"an [m, m] matrix. Raise voice_threshold or max_component_size."
            )
        component = sorted(component)
        for local in _complete_linkage(matrix[component], voice_threshold):
            voice_groups.append([component[i] for i in local])

    voice_cluster: dict[str, str] = {}
    for members in voice_groups:
        label = VOICE_CLUSTER_PREFIX + min(speakers[i] for i in members)
        for i in members:
            voice_cluster[speakers[i]] = label
            split_uf.union(members[0], i)

    split_group: dict[str, str] = {}
    for members in split_uf.components():
        label = SPLIT_GROUP_PREFIX + min(speakers[i] for i in members)
        for i in members:
            split_group[speakers[i]] = label
    return SpeakerClusters(
        voice_cluster=dict(sorted(voice_cluster.items())),
        split_group=dict(sorted(split_group.items())),
        voice_threshold=voice_threshold,
        split_threshold=split_threshold,
    )


def split_group_of(groups: Mapping[str, str] | SpeakerClusters, speaker_key: str) -> str:
    """Split group of a key; keys missing from ``groups`` form their own group."""
    mapping = groups.split_group if isinstance(groups, SpeakerClusters) else groups
    group = mapping.get(speaker_key)
    return group if group else SPLIT_GROUP_PREFIX + speaker_key


def merge_split_groups(
    groups: Mapping[str, str] | SpeakerClusters, links: Iterable[Iterable[str]]
) -> dict[str, str]:
    """Coarsen split groups: every speaker key of one ``links`` entry ends in one group.

    Used to make the split unit bigger than a voice, e.g. one gol game (all speakers of a
    held-out game go to the same split, together with every voice linked to them). Keys
    that appear only in ``links`` join as their own groups. Ids are recomputed as ``"sg:"``
    + the smallest member key, so they stay independent of the input order.
    """
    mapping = groups.split_group if isinstance(groups, SpeakerClusters) else groups
    materialised = [list(link) for link in links]
    keys = sorted(set(mapping) | {k for link in materialised for k in link})
    return _merge_groups(mapping, keys, materialised)


def _merge_groups(
    mapping: Mapping[str, str], keys: Sequence[str], links: Iterable[Iterable[str]]
) -> dict[str, str]:
    position = {k: i for i, k in enumerate(keys)}
    uf = _UnionFind(len(keys))
    first_of_group: dict[str, int] = {}
    for key, group in mapping.items():
        index = position[key]
        uf.union(first_of_group.setdefault(group, index), index)
    for link in links:
        members = [position[k] for k in link if k in position]
        for other in members[1:]:
            uf.union(members[0], other)
    out: dict[str, str] = {}
    for members in uf.components():
        label = SPLIT_GROUP_PREFIX + min(keys[i] for i in members)
        for i in members:
            out[keys[i]] = label
    return dict(sorted(out.items()))


# ================================================================ splitting


@dataclass
class SplitResult:
    split_of: dict[str, str]
    """``key -> split`` for every record that stays."""
    excluded: dict[str, str]
    """``key -> reason`` (``"text_leak"``) for records removed by the text-leak rule."""
    group_split: dict[str, str]
    """``split_group -> split``."""
    stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "split_of": dict(sorted(self.split_of.items())),
            "excluded": dict(sorted(self.excluded.items())),
            "group_split": dict(sorted(self.group_split.items())),
            "stats": self.stats,
            "warnings": list(self.warnings),
        }


def _validate_ratios(ratios: Mapping[str, float], train_split: str) -> dict[str, float]:
    if train_split not in ratios:
        raise ValueError(f"ratios must contain the train split {train_split!r}")
    for name, value in ratios.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"ratio of {name!r} must be a finite number >= 0, got {value}")
    total = math.fsum(ratios.values())
    if total <= 0:
        raise ValueError("ratios must not all be zero")
    return {name: value / total for name, value in ratios.items()}


def assign_splits(
    records: Sequence[UtteranceRecord],
    groups: Mapping[str, str] | SpeakerClusters,
    ratios: Mapping[str, float] | None = None,
    seed: int = 0,
    *,
    train_split: str = "train",
    text_leak_policy: str = "drop_train",
    text_priority: Sequence[str] | None = None,
    ensure_nonempty: bool = True,
    pinned: Mapping[str, str] | None = None,
) -> SplitResult:
    """Assign records to splits by split group, then remove cross-split text duplicates.

    Group assignment: groups are visited in ``sha256(seed:group_id)`` order (deterministic,
    independent of the input order). A group goes to the eval split (every split other
    than ``train_split``) with the largest relative remaining room that it still fits in
    (``filled + duration <= ratio * total duration``); otherwise to train. So eval splits
    meet their duration targets to within one group, and a group larger than an eval
    target (for example one huge single-linkage group) always stays in train.

    Small data: when no group fits an eval split with ratio > 0 and ``ensure_nonempty``,
    the shortest train group is moved there (train always keeps at least one group).
    Every such fallback, and every split that stays empty, is listed in ``warnings``.

    Text leakage: utterances sharing a normalized text (:func:`normalize_text`) must not
    sit in two splits. The split that comes first in ``text_priority`` keeps the text and
    the others' utterances are excluded. Default priority: ``drop_train`` = test, other
    eval splits (by name), train (train loses); ``drop_eval`` = train first (eval loses).

    ``pinned`` (``split_group -> split``) fixes groups before the hashed filling (for
    example a whole held-out corpus to ``test``); their duration counts toward the eval
    targets, so the hashed filling only tops the eval splits up.
    """
    if text_leak_policy not in TEXT_LEAK_POLICIES:
        raise ValueError(f"text_leak_policy must be one of {TEXT_LEAK_POLICIES}")
    shares = _validate_ratios(dict(DEFAULT_RATIOS if ratios is None else ratios), train_split)
    eval_splits = sorted((s for s in shares if s != train_split), key=lambda s: (s != "test", s))
    if text_priority is None:
        priority = (
            [*eval_splits, train_split]
            if text_leak_policy == "drop_train"
            else [train_split, *eval_splits]
        )
    else:
        priority = list(text_priority)
        if set(priority) != set(shares):
            raise ValueError("text_priority must list every split exactly once")
    split_rank = {name: i for i, name in enumerate(priority)}

    mapping = groups.split_group if isinstance(groups, SpeakerClusters) else groups
    record_group = [split_group_of(mapping, r.speaker_key) for r in records]
    durations_of: dict[str, list[float]] = defaultdict(list)
    for record, group in zip(records, record_group, strict=True):
        durations_of[group].append(float(record.duration))
    group_duration = {g: math.fsum(d) for g, d in durations_of.items()}
    total = math.fsum(group_duration.values())
    targets = {s: shares[s] * total for s in eval_splits}

    ordering = sorted(group_duration, key=lambda g: (_hash64(seed, g), g))
    position = {g: i for i, g in enumerate(ordering)}
    filled = dict.fromkeys(eval_splits, 0.0)
    group_split: dict[str, str] = {}
    pins = {g: s for g, s in (pinned or {}).items() if g in group_duration}
    for group, split in pins.items():
        if split not in shares:
            raise ValueError(f"pinned group {group!r}: unknown split {split!r}")
        group_split[group] = split
        if split in filled:
            filled[split] += group_duration[group]
    for group in ordering:
        if group in pins:
            continue
        duration = group_duration[group]
        fits = [
            s for s in eval_splits if targets[s] > 0 and filled[s] + duration <= targets[s] + 1e-9
        ]
        if fits:
            chosen = max(
                fits, key=lambda s: ((targets[s] - filled[s]) / targets[s], -eval_splits.index(s))
            )
            group_split[group] = chosen
            filled[chosen] += duration
        else:
            group_split[group] = train_split

    warnings: list[str] = []
    for split in eval_splits:
        if shares[split] <= 0 or any(v == split for v in group_split.values()):
            continue
        train_groups = [g for g in ordering if group_split[g] == train_split and g not in pins]
        if ensure_nonempty and len(train_groups) >= 2:
            moved = min(train_groups, key=lambda g: (group_duration[g], position[g]))
            group_split[moved] = split
            warnings.append(
                f"{split}: no split group fits its {shares[split]:.4g} share of "
                f"{total:.1f}s; moved the shortest group {moved!r} "
                f"({group_duration[moved]:.1f}s) there"
            )
        elif group_duration:
            warnings.append(f"{split} is empty: not enough split groups ({len(ordering)})")

    # Text leakage.
    norms = [normalize_text(r.text) for r in records]
    owner: dict[str, str] = {}
    for norm, group in zip(norms, record_group, strict=True):
        if not norm:
            continue
        split = group_split[group]
        current = owner.get(norm)
        if current is None or split_rank[split] < split_rank[current]:
            owner[norm] = split
    split_of: dict[str, str] = {}
    excluded: dict[str, str] = {}
    for record, norm, group in zip(records, norms, record_group, strict=True):
        split = group_split[group]
        if norm and owner[norm] != split:
            excluded[record.key] = EXCLUDE_TEXT_LEAK
        else:
            split_of[record.key] = split

    stats = _split_stats(records, record_group, split_of, excluded, group_split, shares, total)
    stats["ungrouped_speakers"] = len(
        {r.speaker_key for r in records if r.speaker_key not in mapping}
    )
    stats["text_leak_policy"] = text_leak_policy
    stats["seed"] = int(seed)
    stats["pinned_groups"] = {
        split: sum(1 for v in pins.values() if v == split) for split in sorted(set(pins.values()))
    }
    for split in shares:
        if shares[split] > 0 and stats["splits"][split]["utterances"] == 0 and records:
            message = f"{split} has no utterances after text-leak removal"
            if not any(w.startswith(f"{split} is empty") for w in warnings):
                warnings.append(message)
    return SplitResult(split_of, excluded, dict(sorted(group_split.items())), stats, warnings)


def _split_stats(
    records: Sequence[UtteranceRecord],
    record_group: Sequence[str],
    split_of: Mapping[str, str],
    excluded: Mapping[str, str],
    group_split: Mapping[str, str],
    shares: Mapping[str, float],
    total: float,
) -> dict[str, Any]:
    kept_dur: dict[str, list[float]] = defaultdict(list)
    lost_dur: dict[str, list[float]] = defaultdict(list)
    speakers: dict[str, set[str]] = defaultdict(set)
    for record, group in zip(records, record_group, strict=True):
        split = group_split[group]
        if record.key in excluded:
            lost_dur[split].append(float(record.duration))
        else:
            kept_dur[split].append(float(record.duration))
            speakers[split].add(record.speaker_key)
    kept_total = math.fsum(math.fsum(v) for v in kept_dur.values())
    per_split = {}
    for split in shares:
        duration = math.fsum(kept_dur[split])
        per_split[split] = {
            "requested_ratio": shares[split],
            "utterances": len(kept_dur[split]),
            "duration": duration,
            "duration_ratio": duration / kept_total if kept_total > 0 else 0.0,
            "groups": sum(1 for v in group_split.values() if v == split),
            "speakers": len(speakers[split]),
            "excluded_utterances": len(lost_dur[split]),
            "excluded_duration": math.fsum(lost_dur[split]),
        }
    return {
        "total_duration": total,
        "groups": len(group_split),
        "excluded": len(excluded),
        "splits": per_split,
    }


# ================================================================ leakage check


@dataclass
class LeakageReport:
    group_leaks: dict[str, list[str]]
    """``split_group -> splits`` for groups seen in more than one split."""
    speaker_leaks: dict[str, list[str]]
    text_leaks_count: int
    text_leaks: dict[str, list[str]]
    """Up to ``max_examples`` leaked normalized texts (sorted) -> splits."""
    audio_leaks_count: int
    cross_split: dict[str, Any]
    """Speaker-centroid similarity across splits (empty if no embeddings were given)."""

    @property
    def ok(self) -> bool:
        return (
            not self.group_leaks
            and not self.speaker_leaks
            and self.text_leaks_count == 0
            and self.audio_leaks_count == 0
            and int(self.cross_split.get("pairs_at_threshold", 0)) == 0
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "group_leaks": self.group_leaks,
            "speaker_leaks": self.speaker_leaks,
            "text_leaks_count": self.text_leaks_count,
            "text_leaks": self.text_leaks,
            "audio_leaks_count": self.audio_leaks_count,
            "cross_split": self.cross_split,
        }


def _crossing(pairs: Sequence[tuple[str, str]]) -> dict[str, list[str]]:
    seen: dict[str, set[str]] = defaultdict(set)
    for item, split in pairs:
        if item:
            seen[item].add(split)
    return {k: sorted(v) for k, v in sorted(seen.items()) if len(v) > 1}


def check_leakage(
    records: Sequence[UtteranceRecord],
    splits: Mapping[str, str] | SplitResult,
    groups: Mapping[str, str] | SpeakerClusters,
    *,
    speaker_embeddings: np.ndarray | None = None,
    similarity_threshold: float = DEFAULT_SPLIT_THRESHOLD,
    top_k: int = 10,
    max_examples: int = 20,
    block_rows: int = DEFAULT_BLOCK_ROWS,
    device: str | torch.device | None = None,
) -> LeakageReport:
    """Check a split for speaker-group, speaker-key, text and audio-hash leakage.

    Records whose key is not in ``splits`` (excluded ones) are ignored. With
    ``speaker_embeddings`` (rows in ``records`` order), per-split speaker profiles are
    compared across every pair of splits (blocked, torch): ``max_cos``,
    ``pairs_at_threshold`` (pairs >= ``similarity_threshold``, i.e. a voice that the
    clustering should have kept on one side) and the ``top_k`` closest pairs.
    """
    split_of = splits.split_of if isinstance(splits, SplitResult) else splits
    mapping = groups.split_group if isinstance(groups, SpeakerClusters) else groups
    members = [i for i, r in enumerate(records) if r.key in split_of]
    assigned = [(records[i], split_of[records[i].key]) for i in members]

    group_leaks = _crossing([(split_group_of(mapping, r.speaker_key), s) for r, s in assigned])
    speaker_leaks = _crossing([(r.speaker_key, s) for r, s in assigned])
    text_all = _crossing([(normalize_text(r.text), s) for r, s in assigned])
    audio_all = _crossing([(r.audio_sha256, s) for r, s in assigned])
    text_examples = dict(list(text_all.items())[:max_examples])

    cross: dict[str, Any] = {}
    if speaker_embeddings is not None:
        emb = np.asarray(speaker_embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(records):
            raise ValueError(f"speaker_embeddings must be [{len(records)}, D]")
        cross = _cross_split_similarity(
            records, emb, split_of, members, similarity_threshold, top_k, block_rows, device
        )
    return LeakageReport(
        group_leaks=group_leaks,
        speaker_leaks=speaker_leaks,
        text_leaks_count=len(text_all),
        text_leaks=text_examples,
        audio_leaks_count=len(audio_all),
        cross_split=cross,
    )


def _cross_split_similarity(
    records: Sequence[UtteranceRecord],
    embeddings: np.ndarray,
    split_of: Mapping[str, str],
    members: Sequence[int],
    threshold: float,
    top_k: int,
    block_rows: int,
    device: str | torch.device | None,
) -> dict[str, Any]:
    """Cross-split speaker similarity (adapted from CuteTTS-jp ``cross_split_similarity``)."""
    by_split: dict[str, list[int]] = defaultdict(list)
    for i in members:
        by_split[split_of[records[i].key]].append(i)
    profiles: dict[str, tuple[list[str], np.ndarray]] = {}
    for split in sorted(by_split):
        idx = by_split[split]
        prof = build_speaker_profiles([records[i] for i in idx], embeddings[idx])
        keys = sorted(prof)
        if keys:
            profiles[split] = (keys, np.stack([prof[k].centroid for k in keys]))

    dev = _device(device)
    per_pair: dict[str, Any] = {}
    candidates: list[tuple[float, str, str, str, str]] = []
    total_hits = 0
    overall: float | None = None
    names = sorted(profiles)
    for a_pos, split_a in enumerate(names):
        for split_b in names[a_pos + 1 :]:
            keys_a, mat_a = profiles[split_a]
            keys_b, mat_b = profiles[split_b]
            right = torch.from_numpy(np.ascontiguousarray(mat_b)).to(dev)
            pair_max = -math.inf
            hits = 0
            for start in range(0, len(keys_a), max(1, block_rows)):
                left = torch.from_numpy(np.ascontiguousarray(mat_a[start : start + block_rows])).to(
                    dev
                )
                sims = torch.clamp(left @ right.T, -1.0, 1.0)
                pair_max = max(pair_max, float(sims.max()))
                hits += int((sims >= threshold).sum())
                k = min(top_k, sims.numel())
                if k > 0:
                    values, flat = torch.topk(sims.reshape(-1), k)
                    width = sims.shape[1]
                    for value, pos in zip(values.tolist(), flat.tolist(), strict=True):
                        row, col = divmod(int(pos), width)
                        candidates.append(
                            (float(value), keys_a[start + row], split_a, keys_b[col], split_b)
                        )
            per_pair[f"{split_a}|{split_b}"] = {"max_cos": pair_max, "pairs_at_threshold": hits}
            total_hits += hits
            overall = pair_max if overall is None else max(overall, pair_max)
    candidates.sort(key=lambda c: (-c[0], c[1], c[3]))
    return {
        "threshold": threshold,
        "max_cos": overall,
        "pairs_at_threshold": total_hits,
        "per_pair": per_pair,
        "top_pairs": [
            {"cos": c[0], "speaker_a": c[1], "split_a": c[2], "speaker_b": c[3], "split_b": c[4]}
            for c in candidates[:top_k]
        ],
    }
