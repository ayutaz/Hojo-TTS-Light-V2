"""Katakana normalization, mora splitting and kana -> phoneme conversion.

Pure Python (standard library only), so rendering works without pymecari.

Normalization rules (:func:`normalize_kana`), applied to every pronunciation before it is
rendered (Mecari output and overrides alike):

* NFKC (half-width katakana -> full width), hiragana -> katakana.
* Long vowel: ``ー`` is kept; ``〜 ~ - − ‐ ― ─`` and the like right after a kana become ``ー``.
* ``ヴ`` -> バ行 (``ヴァ`` -> ``バ``, ``ヴ`` -> ``ブ``, ``ヴュ`` -> ``ビュ``). Mecari's own
  pronunciations already do this (``ヴァイオリン`` -> ``ばいおりん``), so overrides follow
  the same convention. The mora count does not change.
* Obsolete / rare kana: ``ヲ`` -> ``オ``, ``ヰ`` -> ``イ``, ``ヱ`` -> ``エ``, ``ヵ`` -> ``カ``,
  ``ヶ`` -> ``ケ``, ``ヷヸヹヺ`` -> ``バビベボ``. Small kana (``ァィゥェォャュョッヮ``) are kept.
* Everything else (punctuation, Latin letters, digits, Mecari's special symbols) is dropped.
"""

from __future__ import annotations

import unicodedata
from typing import Final

from . import symbols

_HIRA_FIRST, _HIRA_LAST = 0x3041, 0x3096  # ぁ .. ゖ
_KATA_FIRST, _KATA_LAST = 0x30A1, 0x30FA  # ァ .. ヺ
_HIRA_TO_KATA: Final = 0x60

_VU: Final[dict[str, str]] = {
    "ヴァ": "バ",
    "ヴィ": "ビ",
    "ヴェ": "ベ",
    "ヴォ": "ボ",
    "ヴゥ": "ブ",
    "ヴャ": "ビャ",
    "ヴュ": "ビュ",
    "ヴョ": "ビョ",
    "ヴ": "ブ",
}
_RARE: Final[dict[str, str]] = {
    "ヲ": "オ",
    "ヰ": "イ",
    "ヱ": "エ",
    "ヵ": "カ",
    "ヶ": "ケ",
    "ヷ": "バ",
    "ヸ": "ビ",
    "ヹ": "ベ",
    "ヺ": "ボ",
}

#: Small kana that join the previous kana into one mora (Mecari's MoraIterator).
_YOON: Final = frozenset("ァィゥェォヮャュョ")
_NO_YOON_AFTER: Final = _YOON | frozenset("ーッン")


def _is_katakana(ch: str) -> bool:
    return _KATA_FIRST <= ord(ch) <= _KATA_LAST or ch == symbols.LONG_VOWEL


def hiragana_to_katakana(text: str) -> str:
    """Convert hiragana to katakana; other characters are kept."""
    return "".join(
        chr(ord(c) + _HIRA_TO_KATA) if _HIRA_FIRST <= ord(c) <= _HIRA_LAST else c for c in text
    )


def normalize_kana(text: str) -> str:
    """Normalize a pronunciation to the katakana used in the rendered text (see module doc)."""
    s = hiragana_to_katakana(unicodedata.normalize("NFKC", text))
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "ヴ":
            pair = s[i : i + 2]
            if pair in _VU:
                out.append(_VU[pair])
                i += 2
                continue
            out.append(_VU["ヴ"])
        elif ch in symbols.LONG_VOWEL_VARIANTS:
            # "ー" itself is always kept (Mecari counts it as a mora even at the start of
            # a part). The look-alikes are a long vowel only after a kana.
            if ch == symbols.LONG_VOWEL or out:
                out.append(symbols.LONG_VOWEL)
        elif _is_katakana(ch):
            out.append(_RARE.get(ch, ch))
        i += 1
    return "".join(out)


def split_moras(kana: str) -> list[str]:
    """Split normalized katakana into moras, the same way Mecari counts them.

    A kana followed by a small kana (``ャ``, ``ィ``, ...) is one mora unless the first one
    is itself small, ``ー``, ``ッ`` or ``ン``. Non-katakana characters are ignored.
    """
    out: list[str] = []
    s = [c for c in kana if _is_katakana(c)]
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch not in _NO_YOON_AFTER and i + 1 < n and s[i + 1] in _YOON:
            out.append(ch + s[i + 1])
            i += 2
        else:
            out.append(ch)
            i += 1
    return out


# OpenJTalk-style phonemes (the jpcommon mora list). Built from rows to keep it short.
def _build_table() -> dict[str, tuple[str, ...]]:
    t: dict[str, tuple[str, ...]] = {}
    vowels = "aiueo"
    rows = {
        "": "アイウエオ",
        "k": "カキクケコ",
        "g": "ガギグゲゴ",
        "s": "サ_スセソ",
        "z": "ザ_ズゼゾ",
        "t": "タ__テト",
        "d": "ダ__デド",
        "n": "ナニヌネノ",
        "h": "ハヒ_ヘホ",
        "b": "バビブベボ",
        "p": "パピプペポ",
        "m": "マミムメモ",
        "y": "ヤ_ユ_ヨ",
        "r": "ラリルレロ",
        "w": "ワ____",
    }
    for cons, kana in rows.items():
        for k, v in zip(kana, vowels, strict=True):
            if k != "_":
                t[k] = (cons, v) if cons else (v,)
    t.update(
        {
            "シ": ("sh", "i"),
            "ジ": ("j", "i"),
            "チ": ("ch", "i"),
            "ツ": ("ts", "u"),
            "ヂ": ("j", "i"),
            "ヅ": ("z", "u"),
            "フ": ("f", "u"),
            "ン": ("N",),
            "ッ": ("cl",),
            "ヮ": ("w", "a"),
        }
    )
    for small, v in zip("ァィゥェォ", vowels, strict=True):
        t[small] = (v,)
    for small, v in zip("ャュョ", "auo", strict=True):
        t[small] = ("y", v)
    # Palatalized onsets: Xャ Xュ Xェ Xョ
    palatal = {
        "キ": "ky",
        "ギ": "gy",
        "シ": "sh",
        "ジ": "j",
        "チ": "ch",
        "ニ": "ny",
        "ヒ": "hy",
        "ビ": "by",
        "ピ": "py",
        "ミ": "my",
        "リ": "ry",
    }
    for base, cons in palatal.items():
        for small, v in zip("ャュェョ", "aueo", strict=True):
            t[base + small] = (cons, v)
    for base, cons in {"テ": "ty", "デ": "dy"}.items():
        for small, v in zip("ャュョ", "auo", strict=True):
            t[base + small] = (cons, v)
    t.update(
        {
            "イェ": ("y", "e"),
            "ウィ": ("w", "i"),
            "ウェ": ("w", "e"),
            "ウォ": ("w", "o"),
            "クヮ": ("kw", "a"),
            "グヮ": ("gw", "a"),
            "スィ": ("s", "i"),
            "ズィ": ("z", "i"),
            "ツァ": ("ts", "a"),
            "ツィ": ("ts", "i"),
            "ツェ": ("ts", "e"),
            "ツォ": ("ts", "o"),
            "ティ": ("t", "i"),
            "トゥ": ("t", "u"),
            "ディ": ("d", "i"),
            "ドゥ": ("d", "u"),
            "ファ": ("f", "a"),
            "フィ": ("f", "i"),
            "フェ": ("f", "e"),
            "フォ": ("f", "o"),
        }
    )
    return t


_PHONEMES: Final = _build_table()


def mora_to_phonemes(mora: str, prev: str | None = None) -> tuple[str, ...]:
    """Phonemes of one normalized katakana mora. ``prev`` is the previous phoneme (for ``ー``)."""
    if mora == symbols.LONG_VOWEL:
        # OpenJTalk repeats the previous phoneme.
        return (prev,) if prev is not None else ()
    hit = _PHONEMES.get(mora)
    if hit is not None:
        return hit
    out: list[str] = []
    for ch in mora:  # unknown combination: the characters one by one (as OpenJTalk)
        out.extend(_PHONEMES.get(ch, ()))
    return tuple(out)


def kana_to_phonemes(kana: str) -> list[str]:
    """Kana (hiragana or katakana) -> OpenJTalk-style phonemes, after :func:`normalize_kana`.

    ``ー`` repeats the previous phoneme (``トーキョー`` -> ``t o o ky o o``), ``ッ`` -> ``cl``,
    ``ン`` -> ``N``. No devoicing and no ``N`` allophones.
    """
    out: list[str] = []
    for mora in split_moras(normalize_kana(kana)):
        out.extend(mora_to_phonemes(mora, out[-1] if out else None))
    return out
