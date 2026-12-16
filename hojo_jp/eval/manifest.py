"""Evaluation-set manifests (text side) and reference-audio manifests (speaker prompts).

Both are plain JSON files pinned by a SHA-256 over a canonical serialization of their
*content* (items / clips plus name and version). Descriptions and licence notes can be
edited without changing the hash; any change to an id, text, reading, category or audio
pointer changes it. ``load_*`` refuses a file whose stored hash does not match, so an
eval set cannot drift silently between runs (CuteTTS-jp lost a comparison to exactly
that: index-based alignment across v1 -> v2).

Audio is never stored here: ``reference_audio`` / ``target_audio`` / ``ReferenceClip.path``
are paths relative to a data root (or URIs) that a fetch script materializes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

#: Text categories used for per-category CER.
CATEGORIES: tuple[str, ...] = (
    "normal",  # 通常
    "number",  # 数字（漢数字・算用数字・日付・単位）
    "proper_noun",  # 固有名詞
    "long",  # 長文
    "alnum_mixed",  # 英数字混在
    "short",  # 短文
    "phonetic",  # 促音・撥音・長音・無声化（CuteTTS-jp の phonetic subset）
)

GENDERS: tuple[str, ...] = ("F", "M", "U")
DURATION_BUCKETS: tuple[str, ...] = ("short", "mid", "long")
QUALITIES: tuple[str, ...] = ("studio", "crowd", "degraded", "unknown")


class ManifestHashError(ValueError):
    """The manifest content does not match its pinned SHA-256."""


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


def _drop_none(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None and v != {}}


@dataclass(frozen=True)
class EvalItem:
    """One sentence to synthesize and score."""

    id: str
    text: str
    #: Model input when it differs from ``text`` (katakana or Mecari C/D renderings of the
    #: same sentence). Scoring always uses ``text``; ``None`` = synthesize ``text``.
    synth_text: str | None = None
    #: Verified reading in katakana (no punctuation). ``None`` = not hand-verified; the
    #: reading metric then derives it from ``text`` with the configured kana converter.
    reading: str | None = None
    category: str = "normal"
    #: Free-form grouping inside a set (CuteTTS-jp: in_domain / out_of_domain / phonetic).
    subset: str = "main"
    #: Speaker prompt for zero-shot synthesis (path relative to data root, or URI).
    reference_audio: str | None = None
    reference_text: str | None = None
    speaker: str | None = None
    #: Provenance of the text (corpus name, "handwritten", ...).
    source: str | None = None
    #: A real recording of *this* text (ASR floor, F0 / duration references).
    target_audio: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("EvalItem.id must be non-empty")
        if self.category not in CATEGORIES:
            raise ValueError(f"unknown category {self.category!r} (expected one of {CATEGORIES})")

    def to_dict(self) -> dict[str, Any]:
        return _drop_none(asdict(self))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EvalItem:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown EvalItem keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass(frozen=True)
class EvalSet:
    name: str
    version: str
    items: tuple[EvalItem, ...]
    description: str = ""
    license: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = [it.id for it in self.items]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate item ids: {sorted(dup)[:5]}")

    def content_sha256(self) -> str:
        return _sha256(
            {
                "name": self.name,
                "version": self.version,
                "items": [it.to_dict() for it in self.items],
            }
        )

    def by_category(self) -> dict[str, list[EvalItem]]:
        out: dict[str, list[EvalItem]] = {}
        for it in self.items:
            out.setdefault(it.category, []).append(it)
        return out

    def subset(self, ids: Iterable[str]) -> EvalSet:
        wanted = set(ids)
        return EvalSet(
            name=self.name,
            version=self.version,
            items=tuple(it for it in self.items if it.id in wanted),
            description=self.description,
            license=self.license,
            meta=dict(self.meta),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "license": self.license,
            "meta": self.meta,
            "content_sha256": self.content_sha256(),
            "n_items": len(self.items),
            "items": [it.to_dict() for it in self.items],
        }


@dataclass(frozen=True)
class ReferenceClip:
    """One speaker-prompt recording for unseen-speaker (zero-shot) evaluation."""

    id: str
    speaker: str
    gender: str
    source: str
    path: str
    text: str | None = None
    duration_s: float | None = None
    duration_bucket: str | None = None
    quality: str = "unknown"
    #: SHA-256 of the audio file bytes once materialized (pins the exact recording).
    audio_sha256: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.gender not in GENDERS:
            raise ValueError(f"gender must be one of {GENDERS}, got {self.gender!r}")
        if self.duration_bucket is not None and self.duration_bucket not in DURATION_BUCKETS:
            raise ValueError(f"duration_bucket must be one of {DURATION_BUCKETS}")
        if self.quality not in QUALITIES:
            raise ValueError(f"quality must be one of {QUALITIES}")

    def to_dict(self) -> dict[str, Any]:
        return _drop_none(asdict(self))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ReferenceClip:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown ReferenceClip keys: {sorted(unknown)}")
        return cls(**dict(d))


@dataclass(frozen=True)
class ReferenceSet:
    name: str
    version: str
    clips: tuple[ReferenceClip, ...]
    description: str = ""
    license: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = [c.id for c in self.clips]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate clip ids")

    def content_sha256(self) -> str:
        return _sha256(
            {
                "name": self.name,
                "version": self.version,
                "clips": [c.to_dict() for c in self.clips],
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "license": self.license,
            "meta": self.meta,
            "content_sha256": self.content_sha256(),
            "n_clips": len(self.clips),
            "clips": [c.to_dict() for c in self.clips],
        }


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _check(actual: str, stored: str | None, expected: str | None, path: Path) -> None:
    if stored is not None and stored != actual:
        raise ManifestHashError(
            f"{path}: content_sha256 mismatch (stored {stored[:12]}…, actual {actual[:12]}…)"
        )
    if expected is not None and expected != actual:
        raise ManifestHashError(f"{path}: expected sha256 {expected[:12]}…, actual {actual[:12]}…")


def save_eval_set(eval_set: EvalSet, path: str | Path) -> None:
    _write_json(eval_set.to_dict(), Path(path))


def load_eval_set(
    path: str | Path, *, verify: bool = True, expected_sha256: str | None = None
) -> EvalSet:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    eval_set = EvalSet(
        name=str(payload["name"]),
        version=str(payload["version"]),
        items=tuple(EvalItem.from_dict(d) for d in payload["items"]),
        description=str(payload.get("description", "")),
        license=str(payload.get("license", "")),
        meta=dict(payload.get("meta") or {}),
    )
    if verify:
        _check(eval_set.content_sha256(), payload.get("content_sha256"), expected_sha256, path)
    return eval_set


def save_reference_set(ref: ReferenceSet, path: str | Path) -> None:
    _write_json(ref.to_dict(), Path(path))


def load_reference_set(
    path: str | Path, *, verify: bool = True, expected_sha256: str | None = None
) -> ReferenceSet:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    ref = ReferenceSet(
        name=str(payload["name"]),
        version=str(payload["version"]),
        clips=tuple(ReferenceClip.from_dict(d) for d in payload["clips"]),
        description=str(payload.get("description", "")),
        license=str(payload.get("license", "")),
        meta=dict(payload.get("meta") or {}),
    )
    if verify:
        _check(ref.content_sha256(), payload.get("content_sha256"), expected_sha256, path)
    return ref
