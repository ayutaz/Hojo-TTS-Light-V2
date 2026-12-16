"""Kana inventories, vocabulary coverage audit and "related character" candidates.

The related-character table drives the ``related`` embedding initialisation: a kana missing
from the base vocabulary takes the row of the closest kana that *is* in the vocabulary.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# ァ (U+30A1) .. ヺ (U+30FA) and the long-vowel mark ー. Excludes ・ ヽ ヾ ヿ.
KATAKANA: tuple[str, ...] = tuple(chr(c) for c in range(0x30A1, 0x30FB)) + ("ー",)
# ぁ (U+3041) .. ゖ (U+3096). Excludes ゝ ゞ ゟ and the combining marks.
HIRAGANA: tuple[str, ...] = tuple(chr(c) for c in range(0x3041, 0x3097))
ALL_KANA: tuple[str, ...] = KATAKANA + HIRAGANA

_DAKUTEN = "゙"  # combining voiced sound mark
_HANDAKUTEN = "゚"  # combining semi-voiced sound mark
_HIRA_TO_KATA = 0x60

# Small <-> large pairs (katakana and hiragana).
_SIZE_PAIRS: tuple[tuple[str, str], ...] = tuple(
    zip(
        "ァィゥェォッャュョヮヵヶぁぃぅぇぉっゃゅょゎゕゖ",
        "アイウエオツヤユヨワカケあいうえおつやゆよわかけ",
        strict=True,
    )
)
_SIZE_VARIANT: dict[str, str] = {}
for _small, _large in _SIZE_PAIRS:
    _SIZE_VARIANT[_small] = _large
    _SIZE_VARIANT[_large] = _small

# Same modern pronunciation (single characters only).
_SAME_SOUND: dict[str, str] = dict(zip("ヲをヂぢヅづヰゐヱゑ", "オおジじズずイいエえ", strict=True))


class _PieceLookup(Protocol):
    """The subset of ``sentencepiece.SentencePieceProcessor`` used here."""

    def piece_to_id(self, piece: str) -> int: ...

    def unk_id(self) -> int: ...

    def encode(self, text: str, out_type: type[str]) -> list[str]: ...


@dataclass(frozen=True)
class CharCoverage:
    """How one character is tokenised by the base vocabulary."""

    char: str
    in_vocab: bool
    pieces: tuple[str, ...]
    token_ids: tuple[int, ...]

    @property
    def num_tokens(self) -> int:
        return len(self.pieces)

    @property
    def uses_byte_fallback(self) -> bool:
        return any(_is_byte_piece(p) for p in self.pieces)


def _is_byte_piece(piece: str) -> bool:
    return len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">")


def in_vocab(sp: _PieceLookup, piece: str) -> bool:
    return sp.piece_to_id(piece) != sp.unk_id()


def audit_chars(sp: _PieceLookup, chars: Iterable[str]) -> list[CharCoverage]:
    """Tokenise each character on its own (dummy prefix ``▁`` removed)."""
    out: list[CharCoverage] = []
    for ch in chars:
        pieces = list(sp.encode(ch, out_type=str))
        if pieces and pieces[0] == "▁":
            pieces = pieces[1:]
        out.append(
            CharCoverage(
                char=ch,
                in_vocab=in_vocab(sp, ch),
                pieces=tuple(pieces),
                token_ids=tuple(sp.piece_to_id(p) for p in pieces),
            )
        )
    return out


def missing_chars(sp: _PieceLookup, chars: Iterable[str] = ALL_KANA) -> list[str]:
    """Characters that are not a single piece of ``sp`` (in the given order)."""
    return [ch for ch in chars if not in_vocab(sp, ch)]


def _script_counterpart(ch: str) -> str | None:
    code = ord(ch)
    if 0x3041 <= code <= 0x3096:
        return chr(code + _HIRA_TO_KATA)
    if 0x30A1 <= code <= 0x30F6:
        return chr(code - _HIRA_TO_KATA)
    return None


def _base_char(ch: str) -> str | None:
    """清音 for a voiced / semi-voiced kana (ザ -> サ, ポ -> ホ, ヴ -> ウ, ヸ -> ヰ)."""
    nfd = unicodedata.normalize("NFD", ch)
    if len(nfd) == 2 and nfd[1] in (_DAKUTEN, _HANDAKUTEN):
        return nfd[0]
    return None


def _voiced_siblings(ch: str) -> list[str]:
    """Voiced / semi-voiced forms of ``ch`` (ホ -> ボ, ポ)."""
    out = []
    for mark in (_DAKUTEN, _HANDAKUTEN):
        composed = unicodedata.normalize("NFC", ch + mark)
        if len(composed) == 1:
            out.append(composed)
    return out


def _direct_candidates(ch: str) -> list[str]:
    base = _base_char(ch)
    ordered: list[str | None] = [
        _script_counterpart(ch),  # same sound, other script (ホ -> ほ)
        _SAME_SOUND.get(ch),  # same modern pronunciation (ヲ -> オ)
        _SIZE_VARIANT.get(ch),  # small <-> large (ョ <-> ヨ)
        base,  # 清音 (ザ -> サ)
    ]
    ordered.extend(_voiced_siblings(base if base is not None else ch))  # ホ -> ボ, ポ
    return [c for c in ordered if c is not None and c != ch]


def related_candidates(ch: str, max_hops: int = 2) -> tuple[str, ...]:
    """Ordered single characters whose embedding is a sensible initial value for ``ch``.

    Breadth-first over the direct relations (other-script counterpart, same pronunciation,
    small/large variant, 清音, voiced siblings) up to ``max_hops`` steps. ``ch`` itself is
    never included. Non-kana characters have no candidates.
    """
    if ch not in ALL_KANA:
        return ()
    seen = {ch}
    result: list[str] = []
    frontier = [ch]
    for _ in range(max_hops):
        nxt: list[str] = []
        for cur in frontier:
            for cand in _direct_candidates(cur):
                if cand not in seen:
                    seen.add(cand)
                    result.append(cand)
                    nxt.append(cand)
        frontier = nxt
    return tuple(result)
