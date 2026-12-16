"""Optional re-use of the untrained reserved pieces (ids 6..14).

The published tokenizer has 11 USER_DEFINED pieces (ids 4..14). Only ``<|im_start|>`` (4) and
``<|im_end|>`` (5) are used by the prompt; ids 6..14 (``<|audio_start|>`` .. ``</user_inst>``)
were never trained (embedding norm ~0.63 vs ~1.14 overall).

Renaming such a piece in the SentencePiece model makes SentencePiece emit that id for the new
symbol, so prosody marks can be added without new embedding rows. This is **off by default**:
the D notation only needs ``' / | ^ ] # ?``, which are already ordinary pieces.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sentencepiece import sentencepiece_model_pb2 as sp_pb2

RESERVED_TOKEN_IDS: tuple[int, ...] = tuple(range(6, 15))

_USER_DEFINED = sp_pb2.ModelProto.SentencePiece.USER_DEFINED


@dataclass(frozen=True)
class ReservedTokenConfig:
    """Map reserved ids (6..14) to new symbols, e.g. ``{6: "↑", 7: "↓"}``. Empty = unused."""

    assignments: Mapping[int, str] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return bool(self.assignments)


def apply_reserved_tokens(proto: Any, config: ReservedTokenConfig) -> dict[str, int]:
    """Rename reserved pieces of ``proto`` in place; returns ``{symbol: id}``.

    Raises ``ValueError`` for ids outside 6..14, pieces that are not USER_DEFINED, empty or
    NFKC-unstable symbols, symbols already in the vocabulary, and duplicate symbols.
    """
    if not config.enabled:
        return {}
    existing = {p.piece for p in proto.pieces}
    seen: set[str] = set()
    for token_id, symbol in config.assignments.items():
        if token_id not in RESERVED_TOKEN_IDS:
            raise ValueError(f"id {token_id} is not a reserved id {RESERVED_TOKEN_IDS}")
        if token_id >= len(proto.pieces) or proto.pieces[token_id].type != _USER_DEFINED:
            raise ValueError(f"id {token_id} is not a USER_DEFINED piece")
        if not symbol or unicodedata.normalize("NFKC", symbol) != symbol or symbol.isspace():
            raise ValueError(f"symbol {symbol!r} must be non-empty and NFKC-stable")
        if symbol in existing:
            raise ValueError(f"symbol {symbol!r} is already in the vocabulary")
        if symbol in seen:
            raise ValueError(f"symbol {symbol!r} is assigned twice")
        seen.add(symbol)
    for token_id, symbol in config.assignments.items():
        proto.pieces[token_id].piece = symbol
    return {symbol: token_id for token_id, symbol in config.assignments.items()}
