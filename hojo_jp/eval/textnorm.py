"""Text normalization for Japanese CER.

Two definitions are kept side by side, because they answer different questions:

* :func:`normalize_cutetts` -- **byte-for-byte the CuteTTS-jp definition**
  (``scripts/evaluate_japanese_cer.py::normalize``): NFKC, then delete a fixed character
  class ``[\\s、。「」『』・…‥！？!?,.\\-―ー~〜"'()（）]``. Note that it deletes the long
  vowel mark ``ー`` and keeps symbols outside the class (``♪`` ``★`` ``【】``). Use it for
  every number that is compared with CuteTTS-jp (30.94% / 13.38% / 7.12% / 5.59%).
* :func:`normalize_standard` -- the protocol in docs/research/related-work.md §5.7:
  NFKC, then delete ``[\\p{P}\\p{S}\\s]``. Keeps ``ー`` and never strips dakuten (Whisper's
  ``remove_diacritics=True`` would turn が into か; we never call it).

:func:`to_arabic_numerals` is ported from CuteTTS-jp ``src/cutetts/training/reading.py``
(Apache-2.0, Copyright 2026 ayutaz) so that ``cer_numeric`` is identical.
"""

from __future__ import annotations

import re
import unicodedata

import regex

# --- CuteTTS-jp compatible ----------------------------------------------------------------

#: Exactly the class used by CuteTTS-jp's ``normalize`` (do not "fix" it).
CUTETTS_PUNCT = re.compile(r"[\s、。「」『』・…‥！？!?,.\-―ー~〜\"'()（）]")


def normalize_cutetts(text: str) -> str:
    return CUTETTS_PUNCT.sub("", unicodedata.normalize("NFKC", text))


# --- standard (related-work §5.7) ----------------------------------------------------------

_STANDARD_PUNCT = regex.compile(r"[\p{P}\p{S}\s]+")


def normalize_standard(text: str) -> str:
    return _STANDARD_PUNCT.sub("", unicodedata.normalize("NFKC", text))


# --- kana ------------------------------------------------------------------------------------

_HIRA_FIRST, _HIRA_LAST = 0x3041, 0x3096
_KATA_FIRST, _KATA_LAST = 0x30A1, 0x30F6


def hira_to_kata(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if _HIRA_FIRST <= ord(c) <= _HIRA_LAST else c for c in text)


def kata_to_hira(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if _KATA_FIRST <= ord(c) <= _KATA_LAST else c for c in text)


def normalize_kana(text: str, *, drop_long_vowel: bool = False) -> str:
    """Normalize a kana string for Kana-CER: NFKC, hiragana -> katakana, drop P/S/space.

    ``ー`` is kept unless ``drop_long_vowel`` (kana-whisper and pyopenjtalk disagree on
    long vowels: オー vs オウ; report both if in doubt).
    """
    out = hira_to_kata(normalize_standard(text))
    if drop_long_vowel:
        out = out.replace("ー", "")
    return out


# --- numerals (port of CuteTTS-jp reading.py) ------------------------------------------------

_DIGITS = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
_LARGE_UNITS = {"万": 10**4, "億": 10**8, "兆": 10**12}
_NUMERAL_RUN = re.compile(f"[{''.join(set(_DIGITS) | set(_SMALL_UNITS) | set(_LARGE_UNITS))}]+")


def _parse_run(run: str) -> int | None:
    total = section = current = 0
    seen = False
    last_small: int | None = None
    last_large: int | None = None
    for char in run:
        if char in _DIGITS:
            if current:
                return None
            current = _DIGITS[char]
            seen = True
        elif char in _SMALL_UNITS:
            unit = _SMALL_UNITS[char]
            if last_small is not None and unit >= last_small:
                return None
            if current == 0:
                current = 1
            section += current * unit
            current = 0
            last_small = unit
            seen = True
        else:
            unit = _LARGE_UNITS[char]
            if last_large is not None and unit >= last_large:
                return None
            section += current
            if section == 0:
                return None
            total += section * unit
            section = current = 0
            last_small = None
            last_large = unit
            seen = True
    if not seen:
        return None
    return total + section + current


def to_arabic_numerals(text: str) -> str:
    """Kanji numerals -> Arabic digits, applied to *both* sides before ``cer_numeric``."""

    def replace(match: re.Match[str]) -> str:
        run = match.group(0)
        if len(run) == 1 and run in _DIGITS:
            return str(_DIGITS[run])
        if any(c in "〇零" for c in run) and all(c in _DIGITS for c in run):
            return "".join(str(_DIGITS[c]) for c in run)
        value = _parse_run(run)
        return run if value is None else str(value)

    return _NUMERAL_RUN.sub(replace, text)
