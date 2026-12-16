"""Render an :class:`~hojo_jp.text.analysis.Analysis` into one of the text styles A-F.

``render`` is a pure function of (analysis, style, options). Training data and inference
input must both go through it (or :func:`render_tagged`, which also returns the frontend
id to store with training data and compare at inference time).

======  ==========================================================================
Style   Output for ``今日はいい天気ですね。``
======  ==========================================================================
A       original text: ``今日はいい天気ですね。``
B       reading in katakana (``readings`` model): ``キョウハイイテンキデスネ。``
C       pronunciation in katakana: ``キョーワイーテンキデスネ。``
D       pronunciation + accent (see :mod:`hojo_jp.text.symbols`):
        ``キョ'ーワ/イ'ー/テ'ンキデスネ。``
E       moras separated by spaces, with the D symbols as separate units:
        ``キョ ' ー ワ / イ ' ー / テ ' ン キ デ ス ネ 。``
F       OpenJTalk-style phonemes with the D symbols:
        ``ky o ' o w a / i ' i / t e ' N k i d e s u n e 。``
======  ==========================================================================

Pauses and sentence marks are the same for B-F: a pause inside the sentence is ``|``
(``、`` in B and C), a sentence mark (``。 ? !``) replaces it, and the final marks of the
text end the output. Texts with nothing to pronounce render to ``""`` (A: the text).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from . import symbols
from .analysis import AccentPhrase, Analysis, Token
from .kana import mora_to_phonemes, normalize_kana

__all__ = [
    "FrontendMismatchError",
    "MissingReadingError",
    "RenderOptions",
    "Rendered",
    "Style",
    "check_frontend_id",
    "frontend_id",
    "render",
    "render_tagged",
]


class Style(str, Enum):
    A = "A"  # original text
    B = "B"  # reading (katakana)
    C = "C"  # pronunciation (katakana)
    D = "D"  # pronunciation + accent symbols
    E = "E"  # moras + accent symbols, space separated
    F = "F"  # phonemes + accent symbols, space separated


class MissingReadingError(ValueError):
    """Style B needs readings (``MecariFrontend(readings=True)``) and the analysis has none."""


class FrontendMismatchError(ValueError):
    """The frontend id at inference time differs from the one the model was trained with."""


@dataclass(frozen=True)
class RenderOptions:
    """Options of :func:`render`. They are part of the frontend id.

    * ``unknown_accent``: ``"mark"`` writes :data:`symbols.UNKNOWN_ACCENT` after a phrase
      whose accent is unknown (style D/E/F); ``"ignore"`` writes nothing (looks flat).
    * ``final_mark``: ``"keep"`` the final sentence marks of the text, ``"ensure"`` adds
      :data:`symbols.DEFAULT_FINAL_MARK` when there is none, ``"drop"`` removes them.
    """

    unknown_accent: Literal["mark", "ignore"] = "mark"
    final_mark: Literal["keep", "ensure", "drop"] = "keep"


@dataclass(frozen=True)
class Rendered:
    """A rendered text with the id of the frontend configuration that produced it."""

    text: str
    frontend_id: str


# --- layout: phrases and the breaks between them --------------------------------------------


@dataclass(frozen=True)
class _Break:
    marks: str  # "" = plain pause


def _marks(surfaces: Sequence[str]) -> str:
    out: list[str] = []
    for s in surfaces:
        for c in s:
            m = symbols.SENTENCE_MARKS.get(c)
            if m is not None and m not in out:
                out.append(m)
    if len(out) > 1 and symbols.DEFAULT_FINAL_MARK in out:
        out.remove(symbols.DEFAULT_FINAL_MARK)  # "？。" -> "?"
    return "".join(out)


def _layout(a: Analysis, *, by_token: bool) -> tuple[list[AccentPhrase | Token | _Break], str]:
    """Phrases (or speech tokens, for style B) with the breaks between them, + final marks.

    A break before the first unit is dropped; a break inside one accent phrase is ignored
    (Mecari's phrase decides); a break after the last unit becomes the final marks.
    """
    phrases = a.accent_phrases()
    items: list[AccentPhrase | Token | _Break] = []
    pending: list[str] | None = None  # surfaces of the pause tokens since the last unit
    seen_phrase = -1
    phrase_ids: list[int] = []
    for t in a.tokens:
        if t.is_pause:
            pending = (pending or []) + [t.surface]
            continue
        if by_token:
            if not t.has_speech:
                continue
            if pending is not None and items:
                items.append(_Break(_marks(pending)))
            pending = None
            items.append(t)
            continue
        for p in t.parts:
            if p.is_pause:
                pending = pending or []
            if p.special or p.phrase is None:
                continue
            if not phrase_ids or p.phrase != phrase_ids[-1]:
                phrase_ids.append(p.phrase)
                seen_phrase += 1
                if pending is not None and items:
                    items.append(_Break(_marks(pending)))
                items.append(phrases[seen_phrase])
            pending = None
    final = _marks(pending) if pending is not None and items else ""
    return items, final


def _final(items: Sequence[object], final: str, options: RenderOptions) -> str:
    if not items or options.final_mark == "drop":
        return ""
    if options.final_mark == "ensure" and not final:
        return symbols.DEFAULT_FINAL_MARK
    return final


# --- styles ------------------------------------------------------------------------------


def _phrase_units(p: AccentPhrase, options: RenderOptions) -> list[str]:
    """Moras of a phrase with the accent / unknown marks as separate units."""
    units = list(p.moras)
    if p.accent:
        units.insert(p.accent, symbols.ACCENT)
    if p.accent is None and options.unknown_accent == "mark":
        units.append(symbols.UNKNOWN_ACCENT)
    return units


def _render_kana(a: Analysis, options: RenderOptions, *, accent: bool) -> str:
    items, final = _layout(a, by_token=False)
    out: list[str] = []
    prev_item: object = None
    for it in items:
        if isinstance(it, _Break):
            out.append(it.marks or (symbols.PAUSE if accent else symbols.PAUSE_KANA))
        elif isinstance(it, AccentPhrase):
            if accent and isinstance(prev_item, AccentPhrase):
                out.append(symbols.PHRASE_BOUNDARY)
            out.append("".join(_phrase_units(it, options)) if accent else "".join(it.moras))
        prev_item = it
    return "".join(out) + _final(items, final, options)


def _render_units(a: Analysis, options: RenderOptions, *, phonemes: bool) -> str:
    items, final = _layout(a, by_token=False)
    units: list[str] = []
    prev_ph: str | None = None
    prev_item: object = None
    for it in items:
        if isinstance(it, _Break):
            units.append(it.marks or symbols.PAUSE)
            prev_ph = None
        elif isinstance(it, AccentPhrase):
            if isinstance(prev_item, AccentPhrase):
                units.append(symbols.PHRASE_BOUNDARY)
            for u in _phrase_units(it, options):
                if not phonemes or u in (symbols.ACCENT, symbols.UNKNOWN_ACCENT):
                    units.append(u)
                    continue
                phs = mora_to_phonemes(u, prev_ph)
                units.extend(phs)
                if phs:
                    prev_ph = phs[-1]
        prev_item = it
    tail = _final(items, final, options)
    if tail:
        units.append(tail)
    return symbols.UNIT_SEPARATOR.join(units)


def _render_reading(a: Analysis, options: RenderOptions) -> str:
    items, final = _layout(a, by_token=True)
    out: list[str] = []
    for it in items:
        if isinstance(it, _Break):
            out.append(it.marks or symbols.PAUSE_KANA)
        elif isinstance(it, Token):
            if it.reading is None:
                raise MissingReadingError(
                    f"token {it.surface!r} has no reading; style B needs "
                    "MecariFrontend(readings=True)"
                )
            out.append(normalize_kana(it.reading))
    return "".join(out) + _final(items, final, options)


def render(analysis: Analysis, style: Style | str, *, options: RenderOptions | None = None) -> str:
    """Render ``analysis`` in ``style`` (``"A"``-``"F"``). Overrides are applied first."""
    try:
        st = Style(style)
    except ValueError:
        raise ValueError(f"unknown style {style!r}; expected one of A-F") from None
    opts = options or RenderOptions()
    if st is Style.A:
        return analysis.text
    a = analysis.resolved()
    if st is Style.B:
        return _render_reading(a, opts)
    if st is Style.C:
        return _render_kana(a, opts, accent=False)
    if st is Style.D:
        return _render_kana(a, opts, accent=True)
    return _render_units(a, opts, phonemes=st is Style.F)


# --- frontend id -------------------------------------------------------------------------


def frontend_id(
    analysis: Analysis, style: Style | str, *, options: RenderOptions | None = None
) -> str:
    """Identifier of the text frontend configuration: ``"<readable>+<hash12>"``.

    It covers the style, the render options, :data:`symbols.RENDER_VERSION`, every symbol
    constant, and the frontend name / model / release / model SHA256 (and the readings
    model for style B). Store it with training data; at inference time compare it with
    :func:`check_frontend_id`. Example: ``mecari-prons_pitch-D-r1+3f9a0c1b2d4e``.
    """
    st = Style(style)
    opts = options or RenderOptions()
    fe = analysis.frontend
    payload = {
        "render_version": symbols.RENDER_VERSION,
        "style": st.value,
        "options": {"unknown_accent": opts.unknown_accent, "final_mark": opts.final_mark},
        "symbols": {
            "accent": symbols.ACCENT,
            "phrase_boundary": symbols.PHRASE_BOUNDARY,
            "pause": symbols.PAUSE,
            "pause_kana": symbols.PAUSE_KANA,
            "unknown_accent": symbols.UNKNOWN_ACCENT,
            "unit_separator": symbols.UNIT_SEPARATOR,
            "sentence_marks": symbols.SENTENCE_MARKS,
            "default_final_mark": symbols.DEFAULT_FINAL_MARK,
            "pause_chars": sorted(symbols.PAUSE_CHARS),
            "long_vowel_variants": sorted(symbols.LONG_VOWEL_VARIANTS),
        },
        "frontend": None
        if st is Style.A
        else {
            "name": fe.name,
            "model": fe.model,
            "release": fe.release,
            "sha256": fe.sha256,
            "readings_model": fe.readings_model if st is Style.B else None,
            "readings_sha256": fe.readings_sha256 if st is Style.B else None,
        },
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    readable = (
        f"raw-{st.value}-r{symbols.RENDER_VERSION}"
        if st is Style.A
        else f"{fe.name}-{fe.model}-{st.value}-r{symbols.RENDER_VERSION}"
    )
    return f"{readable}+{digest}"


def render_tagged(
    analysis: Analysis, style: Style | str, *, options: RenderOptions | None = None
) -> Rendered:
    """:func:`render` plus :func:`frontend_id`."""
    return Rendered(
        text=render(analysis, style, options=options),
        frontend_id=frontend_id(analysis, style, options=options),
    )


def check_frontend_id(expected: str, actual: str) -> None:
    """Raise :class:`FrontendMismatchError` if the inference frontend differs from training."""
    if expected != actual:
        raise FrontendMismatchError(
            f"text frontend mismatch: trained with {expected!r}, got {actual!r}. "
            "Use the same style, options, symbols and Mecari model as the training data."
        )
