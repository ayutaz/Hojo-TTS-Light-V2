"""JSUT basic5000 eval set with the hand-checked kana of jsut-label.

Source: jsut-label (https://github.com/sarulab-speech/jsut-label) ``text_kana/basic5000.yaml``,
pinned to commit :data:`JSUT_LABEL_COMMIT` (tag-less; CHANGELOG v0.0.4, 2021-09-02) and
SHA-256 :data:`BASIC5000_SHA256`. One entry per utterance::

    BASIC5000_0001:
      text_level0: ...   # JSUT sentence with grammatical errors fixed
      kana_level0: ...   # hiragana for text_level0
      text_level1: ...   # JSUT's own transcript (transcript_utf8.txt)
      text_level2: ...   # what the speaker actually read
      kana_level2: ...   # correct hiragana for text_level2
      kana_level3: ...   # hiragana actually uttered; "、" marks pauses
      phone_level3: ...  # phones from kana_level2 ("-"-separated)
      comment: ...       # optional (2 of 5000 entries)

The kana is the *pronounced* form, written in hiragana: は/へ as particles are わ/え,
long vowels are ``ー`` (きょーわ), を stays を, ヴ is ゔ. Besides hiragana and ``ー`` it
only contains ``、`` (pause), ``？`` (question) and one half-width space; there are no
accent marks (those live in jsut-label ``e2e_symbol/``, which is not used here).

Mapping to :class:`~hojo_jp.eval.manifest.EvalItem`: ``text = text_level2`` (it matches the
recording, ``target_audio``) and ``reading = normalize_jsut_kana(kana_level2)``. See
``eval_sets/jsut_basic5000/README.md`` for the rationale and the licences.

Network access (:func:`download`, :func:`fetch_basic5000_yaml`) is separated from the pure
parsing / conversion functions; tests use a local fixture and a mocked ``urlopen``.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hojo_jp.eval.manifest import EvalItem, EvalSet, save_eval_set
from hojo_jp.eval.textnorm import normalize_kana

# --- pinned source -------------------------------------------------------------------------

JSUT_LABEL_REPO = "sarulab-speech/jsut-label"
#: ``master`` HEAD as of 2026-12 ("Merge pull request #4 ... e2e_symbol", 2021-09-02).
JSUT_LABEL_COMMIT = "1978271ca6212e1ea742da8f149160f5679e8971"
JSUT_LABEL_VERSION = "v0.0.4"  # CHANGELOG.md at that commit
BASIC5000_PATH = "text_kana/basic5000.yaml"
BASIC5000_URL = (
    f"https://raw.githubusercontent.com/{JSUT_LABEL_REPO}/{JSUT_LABEL_COMMIT}/{BASIC5000_PATH}"
)
#: SHA-256 of the file bytes at :data:`JSUT_LABEL_COMMIT` (4,263,120 bytes).
BASIC5000_SHA256: str | None = "9879f4157f057630e095d6397a10ecbd7b459231b5eb009b7f64a4e7c8caef70"
EXPECTED_N_ITEMS = 5000

NAME = "jsut_basic5000"
VERSION = f"jsut-label-{JSUT_LABEL_VERSION}"
SUBSET = "basic5000"
SOURCE = "jsut_ver1.1/basic5000 + jsut-label"
AUDIO_DIR = "jsut_ver1.1/basic5000/wav"
DEFAULT_OUT = Path("data/eval/jsut_basic5000.json")
DEFAULT_CACHE = Path("data/cache/jsut-label") / JSUT_LABEL_COMMIT / "basic5000.yaml"

LICENSE = (
    "Text and kana: jsut-label (https://github.com/sarulab-speech/jsut-label), "
    '"CC-BY-SA 4.0, etc." per its LICENCE.txt: the basic5000 text comes from Wikipedia '
    "(CC-BY-SA 3.0), the TANAKA corpus (CC-BY 2.0) and JSUT (CC-BY-SA 4.0), modified and "
    "with pronunciation added by jsut-label. "
    "Audio (target_audio, not included; obtain JSUT ver1.1 yourself): JSUT corpus, "
    "Saruwatari Lab., The University of Tokyo -- research by academic institutions, "
    "non-commercial research (including within commercial organizations) and personal use; "
    "re-distribution not permitted; commercial use requires contacting the authors / UTokyo TLO. "
    "Cite: Sonobe, Takamichi, Saruwatari, arXiv:1711.00354 (2017)."
)

REQUIRED_FIELDS: tuple[str, ...] = (
    "text_level0",
    "kana_level0",
    "text_level1",
    "text_level2",
    "kana_level2",
    "kana_level3",
    "phone_level3",
)
_OPTIONAL_FIELDS: tuple[str, ...] = ("comment",)
_ID_RE = re.compile(r"BASIC5000_\d{4}")


class ChecksumError(ValueError):
    """Downloaded / cached bytes do not match the pinned SHA-256."""


# --- minimal YAML reader ------------------------------------------------------------------

_KEY_LINE = re.compile(r"([A-Za-z0-9_]+):")
_FIELD_LINE = re.compile(r"  ([A-Za-z0-9_]+): (.*)")
#: Plain scalars that YAML 1.1 would not read as a string, or that need real YAML syntax.
_NON_STR = re.compile(
    r"~|null|Null|NULL|true|True|TRUE|false|False|FALSE|yes|Yes|YES|no|No|NO"
    r"|on|On|ON|off|Off|OFF|[-+]?(\.[0-9]+|[0-9][0-9_]*(\.[0-9_]*)?([eE][-+]?[0-9]+)?)"
)
_INDICATORS = frozenset("'\"|>&*!%@`{}[]#,?-:")


def _plain_scalar(value: str, lineno: int) -> str:
    def bad(why: str) -> ValueError:
        return ValueError(f"line {lineno}: unsupported YAML value ({why}): {value!r}")

    if not value.strip():
        raise bad("empty")
    if value != value.strip():
        raise bad("surrounding whitespace")
    if value[0] in _INDICATORS:
        raise bad("starts with a YAML indicator")
    if " #" in value or ": " in value or value.endswith(":"):
        raise bad("comment or mapping inside a value")
    if _NON_STR.fullmatch(value):
        raise bad("not a string scalar")
    return value


def parse_text_kana_yaml(text: str) -> dict[str, dict[str, str]]:
    """Parse the two-level ``id: {field: value}`` YAML used by jsut-label ``text_kana/``.

    Only what that file uses is accepted -- an unindented ``key:`` line followed by
    ``  field: plain value`` lines -- and anything else (quotes, block scalars, comments,
    other indents, duplicates) raises ``ValueError``, so a format change cannot be
    misread silently. For accepted input the result equals ``yaml.safe_load``.
    """
    out: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for lineno, raw_line in enumerate(text.lstrip("﻿").splitlines(), start=1):
        line = raw_line.rstrip("\r")
        if not line.strip():
            continue
        if m := _KEY_LINE.fullmatch(line):
            key = m.group(1)
            if key in out:
                raise ValueError(f"line {lineno}: duplicate id {key!r}")
            current = out[key] = {}
            continue
        if m := _FIELD_LINE.fullmatch(line):
            if current is None:
                raise ValueError(f"line {lineno}: field before any id")
            name, value = m.group(1), m.group(2)
            if name in current:
                raise ValueError(f"line {lineno}: duplicate field {name!r}")
            current[name] = _plain_scalar(value, lineno)
            continue
        raise ValueError(f"line {lineno}: unsupported YAML line: {line!r}")
    return out


# --- entries ------------------------------------------------------------------------------


@dataclass(frozen=True)
class JsutLabelEntry:
    """One utterance of jsut-label ``text_kana/basic5000.yaml``."""

    id: str
    text_level0: str
    kana_level0: str
    text_level1: str
    text_level2: str
    kana_level2: str
    kana_level3: str
    phone_level3: str
    comment: str | None = None


def parse_basic5000(text: str) -> list[JsutLabelEntry]:
    """Parse ``basic5000.yaml`` into entries (file order), checking ids and fields."""
    entries: list[JsutLabelEntry] = []
    for uid, fields in parse_text_kana_yaml(text).items():
        if not _ID_RE.fullmatch(uid):
            raise ValueError(f"unexpected utterance id {uid!r} (expected BASIC5000_NNNN)")
        missing = [f for f in REQUIRED_FIELDS if f not in fields]
        if missing:
            raise ValueError(f"{uid}: missing fields {missing}")
        unknown = sorted(set(fields) - set(REQUIRED_FIELDS) - set(_OPTIONAL_FIELDS))
        if unknown:
            raise ValueError(f"{uid}: unknown fields {unknown}")
        entries.append(JsutLabelEntry(id=uid, **fields))
    return entries


# --- conversion (pure) --------------------------------------------------------------------

_KATAKANA_ONLY = re.compile(r"[ァ-ヺー]+")
_DIGIT = re.compile(r"[0-9０-９]")


def normalize_jsut_kana(kana: str) -> str:
    """jsut-label hiragana -> the project reading form (pronounced katakana, no punctuation).

    Rules (same as :func:`hojo_jp.eval.textnorm.normalize_kana`, which the Kana-CER uses):
    NFKC, hiragana -> katakana (ゔ -> ヴ), drop punctuation / symbols / spaces (``、`` pauses,
    ``？``), keep ``ー``. ヲ and ヴ are kept as is (pyopenjtalk ``g2p(kana=True)`` writes them
    the same way). The jsut-label kana is already the pronounced form (particle は -> わ,
    long vowels as ``ー``), so nothing is rewritten. Raises ``ValueError`` if anything other
    than katakana and ``ー`` remains, or if the result is empty.
    """
    out = normalize_kana(kana)
    if not _KATAKANA_ONLY.fullmatch(out):
        raise ValueError(f"kana {kana!r} does not normalize to katakana (got {out!r})")
    return out


def categorize(text: str) -> str:
    """``"number"`` if the sentence has an Arabic digit (ASCII or full-width), else ``"normal"``.

    Kanji numerals are ignored: 一 / 万 / 千 appear in many ordinary words (一緒, 万一).
    """
    return "number" if _DIGIT.search(text) else "normal"


def entry_to_item(entry: JsutLabelEntry) -> EvalItem:
    """``text_level2`` + normalized ``kana_level2``; differences are kept in ``meta``.

    ``meta["jsut_transcript"]``: ``text_level1`` (JSUT's transcript) when it differs from the
    text actually read; ``meta["kana_level3"]``: the uttered kana when its normalized form
    differs from ``reading`` (pauses alone do not count); ``meta["comment"]``: jsut-label note.
    """
    reading = normalize_jsut_kana(entry.kana_level2)
    meta: dict[str, Any] = {}
    if entry.text_level1 != entry.text_level2:
        meta["jsut_transcript"] = entry.text_level1
    uttered = normalize_jsut_kana(entry.kana_level3)
    if uttered != reading:
        meta["kana_level3"] = uttered
    if entry.comment is not None:
        meta["comment"] = entry.comment
    return EvalItem(
        id=entry.id,
        text=entry.text_level2,
        reading=reading,
        category=categorize(entry.text_level2),
        subset=SUBSET,
        speaker="jsut",
        source=SOURCE,
        target_audio=f"{AUDIO_DIR}/{entry.id}.wav",
        meta=meta,
    )


def select_entries(
    entries: Sequence[JsutLabelEntry], *, limit: int | None = None, seed: int | None = None
) -> list[JsutLabelEntry]:
    """Pick ``limit`` entries: the first ones (``seed=None``) or a seeded sample, in id order."""
    items = list(entries)
    if limit is None:
        return items
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if limit >= len(items):
        return items
    if seed is None:
        return items[:limit]
    picked = set(random.Random(seed).sample(range(len(items)), limit))
    return [e for i, e in enumerate(items) if i in picked]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_eval_set(
    yaml_bytes: bytes,
    *,
    limit: int | None = None,
    seed: int | None = None,
    source_url: str = BASIC5000_URL,
    commit: str = JSUT_LABEL_COMMIT,
) -> EvalSet:
    """Build the :class:`EvalSet` from the bytes of ``basic5000.yaml`` (pure, no I/O)."""
    entries = parse_basic5000(yaml_bytes.decode("utf-8"))
    chosen = select_entries(entries, limit=limit, seed=seed)
    return EvalSet(
        name=NAME,
        version=VERSION,
        items=tuple(entry_to_item(e) for e in chosen),
        description=(
            "JSUT basic5000 (single female speaker) with the hand-checked pronunciations of "
            "jsut-label: text = text_level2 (as read), reading = kana_level2 normalized to "
            "katakana. target_audio points into a separately obtained jsut_ver1.1."
        ),
        license=LICENSE,
        meta={
            "source_url": source_url,
            "repo": f"https://github.com/{JSUT_LABEL_REPO}",
            "commit": commit,
            "jsut_label_version": JSUT_LABEL_VERSION,
            "file": BASIC5000_PATH,
            "file_sha256": sha256_hex(yaml_bytes),
            "n_total": len(entries),
            "selection": {"limit": limit, "seed": seed},
            "text_field": "text_level2",
            "reading_field": "kana_level2",
            "category_rule": "number if [0-9０-９] in text else normal",
        },
    )


# --- network ------------------------------------------------------------------------------


def _verify(data: bytes, expected_sha256: str | None, what: str) -> None:
    if expected_sha256 is None:
        return
    actual = sha256_hex(data)
    if actual != expected_sha256:
        raise ChecksumError(f"{what}: sha256 {actual} != expected {expected_sha256}")


def download(url: str, *, expected_sha256: str | None, timeout: float = 60.0) -> bytes:
    """GET ``url`` and verify its SHA-256 (``None`` = not pinned, accept as is)."""
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (fixed https URL)
        data: bytes = resp.read()
    _verify(data, expected_sha256, url)
    return data


def fetch_basic5000_yaml(
    *,
    cache_path: Path | None = None,
    url: str = BASIC5000_URL,
    expected_sha256: str | None = BASIC5000_SHA256,
    timeout: float = 60.0,
) -> bytes:
    """Return the pinned ``basic5000.yaml`` bytes, from ``cache_path`` if it verifies."""
    if cache_path is not None and cache_path.is_file():
        cached = cache_path.read_bytes()
        try:
            _verify(cached, expected_sha256, str(cache_path))
        except ChecksumError:
            pass
        else:
            return cached
    data = download(url, expected_sha256=expected_sha256, timeout=timeout)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(cache_path)
    return data


# --- CLI ----------------------------------------------------------------------------------


def main(
    argv: Sequence[str] | None = None,
    *,
    default_out: Path = DEFAULT_OUT,
    default_cache: Path = DEFAULT_CACHE,
) -> int:
    p = argparse.ArgumentParser(
        description="Build the JSUT basic5000 EvalSet from jsut-label (pinned commit)."
    )
    p.add_argument("--out", type=Path, default=default_out, help=f"output JSON ({default_out})")
    p.add_argument("--cache", type=Path, default=default_cache, help="download cache file")
    p.add_argument("--no-cache", action="store_true", help="always download, keep no copy")
    p.add_argument("--input", type=Path, help="use a local basic5000.yaml instead of downloading")
    p.add_argument("--limit", type=int, help="keep only N sentences")
    p.add_argument("--seed", type=int, help="with --limit: seeded random sample (else first N)")
    p.add_argument("--timeout", type=float, default=60.0)
    args = p.parse_args(argv)

    expected = BASIC5000_SHA256  # looked up at call time
    if args.input is not None:
        data = args.input.read_bytes()
        _verify(data, expected, str(args.input))
    else:
        data = fetch_basic5000_yaml(
            cache_path=None if args.no_cache else args.cache,
            url=BASIC5000_URL,
            expected_sha256=expected,
            timeout=args.timeout,
        )
    eval_set = build_eval_set(data, limit=args.limit, seed=args.seed)
    if args.limit is None and len(eval_set.items) != EXPECTED_N_ITEMS:
        print(
            f"warning: {len(eval_set.items)} items (expected {EXPECTED_N_ITEMS})", file=sys.stderr
        )
    save_eval_set(eval_set, args.out)
    cats = {k: len(v) for k, v in sorted(eval_set.by_category().items())}
    print(
        f"wrote {args.out}: {len(eval_set.items)} items {cats} "
        f"content_sha256={eval_set.content_sha256()} file_sha256={eval_set.meta['file_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
