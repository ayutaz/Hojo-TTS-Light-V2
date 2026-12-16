"""Text -> reading (kana) converters for the Reading / Kana CER.

``pyopenjtalk_cutetts`` reproduces CuteTTS-jp ``src/cutetts/training/yomi.py::reading_form``
(Apache-2.0, Copyright 2026 ayutaz) exactly: ``pyopenjtalk.run_frontend`` (CuteTTS-jp uses
pyopenjtalk-plus), skip POS {記号, フィラー, その他}, take ``read`` (not ``pron``: ``pron``
lengthens kana and kanji input differently), katakana -> hiragana, then drop
``、。「」『』・…‥！？!?,.-―ー~〜"'()（）`` and whitespace (the long vowel mark goes too).
Both the reference text and the ASR hypothesis go through it, then the CuteTTS CER.

The other converters return katakana and are meant for the standard Kana-CER:

* ``pyopenjtalk`` -- same frontend, katakana, ``ー`` kept.
* ``mecari`` -- Google Mecari via pymecari (docs/research/mecari-frontend.md).

Any converter's own reading mistakes enter *both* sides (J-HARD-TTS-Eval's known
weakness); a verified ``EvalItem.reading`` avoids that for the reference side.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, lru_cache

from .textnorm import hira_to_kata, kata_to_hira, normalize_kana

ReadingConverter = Callable[[str], str]

_SKIP_POS = frozenset({"記号", "フィラー", "その他"})
_CUTETTS_READING_PUNCT = frozenset("、。「」『』・…‥！？!?,.-―ー~〜\"'()（）" + " 　\t\n")


def _openjtalk_read(text: str) -> str:
    import pyopenjtalk

    parts: list[str] = []
    for word in pyopenjtalk.run_frontend(text):
        if (word.get("pos") or "") in _SKIP_POS:
            continue
        parts.append(word.get("read") or word.get("string") or "")
    return "".join(parts)


def reading_form_cutetts(text: str) -> str:
    """CuteTTS-jp ``reading_form``: hiragana reading without punctuation and ``ー``."""
    if not text:
        return ""
    return "".join(
        c for c in kata_to_hira(_openjtalk_read(text)) if c not in _CUTETTS_READING_PUNCT
    )


def reading_openjtalk_katakana(text: str) -> str:
    return normalize_kana(hira_to_kata(_openjtalk_read(text))) if text else ""


def reading_mecari_katakana(text: str) -> str:
    import pymecari

    return normalize_kana(pymecari.reading(text)) if text else ""


_CONVERTERS: dict[str, ReadingConverter] = {
    "pyopenjtalk_cutetts": reading_form_cutetts,
    "pyopenjtalk": reading_openjtalk_katakana,
    "mecari": reading_mecari_katakana,
}


def available_converters() -> tuple[str, ...]:
    return tuple(_CONVERTERS)


@cache
def get_reading_converter(name: str) -> ReadingConverter:
    """Return a memoized converter (``KeyError`` for unknown names)."""
    if name not in _CONVERTERS:
        raise KeyError(f"unknown reading converter {name!r}; known: {available_converters()}")
    return lru_cache(maxsize=65536)(_CONVERTERS[name])
