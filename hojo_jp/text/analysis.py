"""The saved result of the Japanese frontend (Mecari) and its JSON / JSONL form.

An :class:`Analysis` keeps what Mecari returned for one text, unchanged: short-unit
tokens (surface, character span, pronunciation parts with accent phrase number and
accent nucleus), plus the original and normalized text and the model version / SHA256.
It is saved at preprocessing time; every text style is rendered from it later by
:func:`hojo_jp.text.render` without running Mecari again.

Reading fixes are kept apart from Mecari's output as :class:`Override` entries
(surface -> pronunciation, nucleus). They are applied by :meth:`Analysis.resolved`
(which ``render`` calls), so the saved tokens always stay what the model said.

Accent semantics follow pymecari:

* ``PronPart.accent``: nucleus mora position inside the part, 1-based. ``0`` = the pitch
  does not fall inside this part. ``None`` = no accent information.
* ``AccentPhrase.accent``: nucleus mora position inside the phrase, 1-based. ``0`` =
  heiban (flat). ``None`` = unknown (a part without accent information comes before
  the nucleus, or no part has accent information).
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import symbols
from .kana import normalize_kana, split_moras

__all__ = [
    "SCHEMA_VERSION",
    "AccentPhrase",
    "Analysis",
    "FrontendInfo",
    "Override",
    "PronPart",
    "Token",
    "read_jsonl",
    "write_jsonl",
]

#: Version of the JSON layout written by :meth:`Analysis.to_dict`.
SCHEMA_VERSION = 1


def _is_pause_label(pron: str) -> bool:
    # Mecari's pause labels: sil-s / sil-m / sil-l, and "*" (unknown, also closes a phrase).
    return pron.startswith("sil") or pron == "*"


@dataclass(frozen=True)
class PronPart:
    """One pronunciation part of a token.

    ``pron`` is the raw pronunciation as Mecari gives it (hiragana), or the special
    label (``sil-m``, ``∅``, ``*``) when ``special``. ``phrase`` is the 0-based accent
    phrase number in the sentence (``None`` for special parts).
    """

    pron: str
    special: bool = False
    phrase: int | None = None
    accent: int | None = None

    @property
    def is_pause(self) -> bool:
        return self.special and _is_pause_label(self.pron)

    @property
    def kana(self) -> str:
        """Normalized katakana pronunciation (``""`` for special parts)."""
        return "" if self.special else normalize_kana(self.pron)

    @property
    def moras(self) -> tuple[str, ...]:
        return tuple(split_moras(self.kana))

    def to_dict(self) -> dict[str, Any]:
        if self.special:
            return {"pron": self.pron, "special": True}
        return {"pron": self.pron, "phrase": self.phrase, "accent": self.accent}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PronPart:
        phrase = d.get("phrase")
        accent = d.get("accent")
        return cls(
            pron=str(d["pron"]),
            special=bool(d.get("special", False)),
            phrase=None if phrase is None else int(phrase),
            accent=None if accent is None else int(accent),
        )


@dataclass(frozen=True)
class Token:
    """A short-unit (SUW) token. ``start``/``end`` are ``str`` offsets in ``Analysis.text``.

    ``reading`` is the reading (furigana form, ``readings`` model, hiragana) when it was
    analyzed, else ``None``. It is only used by style B.
    """

    surface: str
    start: int
    end: int
    parts: tuple[PronPart, ...]
    semiotic: str | None = None
    foreign: bool = False
    reading: str | None = None

    @property
    def pron(self) -> str:
        """Normalized katakana pronunciation of the non-special parts."""
        return "".join(p.kana for p in self.parts)

    @property
    def phrases(self) -> tuple[int, ...]:
        """Accent phrase numbers of this token's parts (a number token can have several)."""
        out: list[int] = []
        for p in self.parts:
            if p.phrase is not None and p.phrase not in out:
                out.append(p.phrase)
        return tuple(out)

    @property
    def has_speech(self) -> bool:
        return any(p.phrase is not None and p.kana for p in self.parts)

    @property
    def is_pause(self) -> bool:
        """A pause token: a Mecari pause part, or a surface made only of pause punctuation."""
        if self.has_speech:
            return False
        if any(p.is_pause for p in self.parts):
            return True
        chars = [c for c in self.surface if not c.isspace()]
        return bool(chars) and all(c in symbols.PAUSE_CHARS for c in chars)

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "start": self.start,
            "end": self.end,
            "semiotic": self.semiotic,
            "foreign": self.foreign,
            "reading": self.reading,
            "parts": [p.to_dict() for p in self.parts],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Token:
        semiotic = d.get("semiotic")
        reading = d.get("reading")
        return cls(
            surface=str(d["surface"]),
            start=int(d["start"]),
            end=int(d["end"]),
            parts=tuple(PronPart.from_dict(p) for p in d.get("parts", ())),
            semiotic=None if semiotic is None else str(semiotic),
            foreign=bool(d.get("foreign", False)),
            reading=None if reading is None else str(reading),
        )


@dataclass(frozen=True)
class FrontendInfo:
    """Which frontend, model and binding produced an analysis (for reproducibility)."""

    name: str = "mecari"
    model: str = "prons_pitch"
    release: str | None = None
    sha256: str | None = None
    binding: str | None = None
    binding_version: str | None = None
    readings_model: str | None = None
    readings_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "release": self.release,
            "sha256": self.sha256,
            "binding": self.binding,
            "binding_version": self.binding_version,
            "readings_model": self.readings_model,
            "readings_sha256": self.readings_sha256,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FrontendInfo:
        def opt(key: str) -> str | None:
            v = d.get(key)
            return None if v is None else str(v)

        return cls(
            name=str(d.get("name", "mecari")),
            model=str(d.get("model", "prons_pitch")),
            release=opt("release"),
            sha256=opt("sha256"),
            binding=opt("binding"),
            binding_version=opt("binding_version"),
            readings_model=opt("readings_model"),
            readings_sha256=opt("readings_sha256"),
        )


@dataclass(frozen=True)
class Override:
    """A reading fix: replace the tokens spelling ``surface`` with one pronunciation.

    * ``surface`` must start and end on token boundaries (it can span several tokens).
      Every such occurrence in the text is replaced.
    * ``pron``: pronunciation (hiragana or katakana, normalized like Mecari output).
    * ``accent``: nucleus mora inside ``pron`` (1-based), ``0`` = no fall inside it,
      ``None`` = unknown.
    * ``reading``: reading for style B (defaults to ``pron``).
    * ``phrase_start``: the override starts a new accent phrase (``False``: it continues
      the previous phrase). Tokens after it stay in its phrase if they were in the phrase
      of the replaced tokens.
    """

    surface: str
    pron: str
    accent: int | None = None
    reading: str | None = None
    phrase_start: bool = True

    def __post_init__(self) -> None:
        if not self.surface:
            raise ValueError("Override.surface must not be empty")
        if self.accent is not None and self.accent < 0:
            raise ValueError(f"Override.accent must be >= 0 or None, got {self.accent}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "pron": self.pron,
            "accent": self.accent,
            "reading": self.reading,
            "phrase_start": self.phrase_start,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Override:
        accent = d.get("accent")
        reading = d.get("reading")
        return cls(
            surface=str(d["surface"]),
            pron=str(d["pron"]),
            accent=None if accent is None else int(accent),
            reading=None if reading is None else str(reading),
            phrase_start=bool(d.get("phrase_start", True)),
        )


@dataclass(frozen=True)
class AccentPhrase:
    """An accent phrase: normalized katakana moras and the phrase-level nucleus."""

    moras: tuple[str, ...]
    accent: int | None
    token_indices: tuple[int, ...]


class _PhraseBuilder:
    """Same rules as pymecari's ``build_accent_phrases`` (nucleus, unknown, clamping)."""

    def __init__(self) -> None:
        self.moras: list[str] = []
        self.tokens: list[int] = []
        self.nucleus: int | None = None
        self.any_accent = False
        self.unknown_before_nucleus = False

    def add(self, token_index: int, part: PronPart) -> None:
        part_moras = list(part.moras)
        if part.accent is not None:
            self.any_accent = True
            if part.accent > 0 and self.nucleus is None and not self.unknown_before_nucleus:
                self.nucleus = len(self.moras) + min(part.accent, len(part_moras))
        elif part_moras and (self.nucleus is None or self.nucleus <= 0):
            self.unknown_before_nucleus = True
        if not self.tokens or self.tokens[-1] != token_index:
            self.tokens.append(token_index)
        self.moras.extend(part_moras)

    def build(self) -> AccentPhrase:
        accent: int | None
        if not self.any_accent or self.unknown_before_nucleus:
            accent = None
        elif self.nucleus is None or self.nucleus <= 0:
            accent = 0
        else:
            accent = self.nucleus
        return AccentPhrase(tuple(self.moras), accent, tuple(self.tokens))


@dataclass(frozen=True)
class Analysis:
    """Frontend analysis of one text. See the module docstring."""

    text: str
    normalized_text: str
    tokens: tuple[Token, ...]
    frontend: FrontendInfo = field(default_factory=FrontendInfo)
    overrides: tuple[Override, ...] = ()
    utt_id: str | None = None
    schema: int = SCHEMA_VERSION

    # -- derived ----------------------------------------------------------------------

    def accent_phrases(self) -> tuple[AccentPhrase, ...]:
        """Accent phrases of the stored tokens (overrides not applied; see :meth:`resolved`)."""
        phrases: list[AccentPhrase] = []
        current: _PhraseBuilder | None = None
        current_id: int | None = None
        for i, token in enumerate(self.tokens):
            for part in token.parts:
                if part.special or part.phrase is None:
                    continue
                if current is None or part.phrase != current_id:
                    if current is not None:
                        phrases.append(current.build())
                    current, current_id = _PhraseBuilder(), part.phrase
                current.add(i, part)
        if current is not None:
            phrases.append(current.build())
        return tuple(phrases)

    @property
    def has_unknown_accent(self) -> bool:
        """True if a phrase (after overrides) has an unknown accent."""
        return any(p.accent is None for p in self.resolved().accent_phrases())

    # -- overrides --------------------------------------------------------------------

    def with_overrides(self, overrides: Iterable[Override]) -> Analysis:
        """Return a copy with ``overrides`` added (tokens are not changed)."""
        return replace(self, overrides=self.overrides + tuple(overrides))

    def resolved(self) -> Analysis:
        """Return a copy with the overrides applied to the tokens (and none left pending)."""
        if not self.overrides:
            return self
        return replace(
            self, tokens=_apply_overrides(self.text, self.tokens, self.overrides), overrides=()
        )

    # -- serialization ----------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "id": self.utt_id,
            "text": self.text,
            "normalized_text": self.normalized_text,
            "frontend": self.frontend.to_dict(),
            "tokens": [t.to_dict() for t in self.tokens],
            "overrides": [o.to_dict() for o in self.overrides],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Analysis:
        schema = int(d.get("schema", SCHEMA_VERSION))
        if schema > SCHEMA_VERSION:
            raise ValueError(
                f"analysis schema {schema} is newer than supported ({SCHEMA_VERSION}); "
                "update hojo_jp"
            )
        utt_id = d.get("id")
        text = str(d["text"])
        return cls(
            text=text,
            normalized_text=str(d.get("normalized_text", text)),
            tokens=tuple(Token.from_dict(t) for t in d.get("tokens", ())),
            frontend=FrontendInfo.from_dict(d.get("frontend", {})),
            overrides=tuple(Override.from_dict(o) for o in d.get("overrides", ())),
            utt_id=None if utt_id is None else str(utt_id),
            schema=schema,
        )

    def to_json(self) -> str:
        """One-line JSON (a JSONL record)."""
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> Analysis:
        return cls.from_dict(json.loads(line))


def write_jsonl(path: str | Path, analyses: Iterable[Analysis]) -> int:
    """Write analyses as JSONL (UTF-8). Returns the number of records."""
    n = 0
    with Path(path).open("w", encoding="utf-8") as f:
        for a in analyses:
            f.write(a.to_json())
            f.write("\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[Analysis]:
    """Read analyses from JSONL (blank lines are skipped)."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Analysis.from_json(line)


# --- applying overrides ------------------------------------------------------------------


def _find_spans(text: str, tokens: Sequence[Token], surface: str) -> list[tuple[int, int]]:
    """Token index ranges [i, j] (inclusive) whose text is exactly ``surface``."""
    starts = {t.start: i for i, t in enumerate(tokens)}
    ends = {t.end: i for i, t in enumerate(tokens)}
    out: list[tuple[int, int]] = []
    pos = text.find(surface)
    while pos >= 0:
        i, j = starts.get(pos), ends.get(pos + len(surface))
        if i is not None and j is not None and i <= j:
            out.append((i, j))
            pos = text.find(surface, pos + len(surface))
        else:
            pos = text.find(surface, pos + 1)
    return out


def _apply_overrides(
    text: str, tokens: tuple[Token, ...], overrides: Sequence[Override]
) -> tuple[Token, ...]:
    # 1. Phrase-start flags of the current word parts (a new phrase number = a start).
    flagged: list[tuple[Token, list[tuple[PronPart, bool]]]] = []
    prev: int | None = None
    for t in tokens:
        parts: list[tuple[PronPart, bool]] = []
        for p in t.parts:
            if p.is_pause:
                prev = None
            if p.special or p.phrase is None:
                parts.append((p, False))
                continue
            parts.append((p, p.phrase != prev))
            prev = p.phrase
        flagged.append((t, parts))

    # 2. Replace token ranges. Earlier overrides win when ranges overlap.
    taken: dict[int, tuple[int, Override]] = {}  # first token index -> (last index, override)
    used: set[int] = set()
    for o in overrides:
        spans = [
            (i, j)
            for i, j in _find_spans(text, tokens, o.surface)
            if not used & set(range(i, j + 1))
        ]
        if not spans:
            warnings.warn(
                f"override {o.surface!r} does not match token boundaries; ignored",
                UserWarning,
                stacklevel=4,
            )
            continue
        for i, j in spans:
            taken[i] = (j, o)
            used.update(range(i, j + 1))

    merged: list[tuple[Token, list[tuple[PronPart, bool]]]] = []
    k = 0
    while k < len(flagged):
        if k in taken:
            j, o = taken[k]
            first, last = tokens[k], tokens[j]
            part = PronPart(pron=o.pron, phrase=-1, accent=o.accent)
            tok = Token(
                surface=text[first.start : last.end],
                start=first.start,
                end=last.end,
                parts=(part,),
                reading=o.reading if o.reading is not None else o.pron,
            )
            merged.append((tok, [(part, o.phrase_start)]))
            k = j + 1
        else:
            merged.append(flagged[k])
            k += 1

    # 3. Renumber the phrases from the flags.
    out: list[Token] = []
    current: int | None = None
    counter = -1
    for t, parts in merged:
        new_parts: list[PronPart] = []
        for p, start in parts:
            if p.is_pause:
                current = None
            if p.special or p.phrase is None:
                new_parts.append(p)
                continue
            if start or current is None:
                counter += 1
                current = counter
            new_parts.append(replace(p, phrase=current))
        out.append(replace(t, parts=tuple(new_parts)))
    return tuple(out)
