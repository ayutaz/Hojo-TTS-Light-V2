"""Initial values for the text-embedding rows of newly added pieces.

Strategies (choose per run; ``related`` is the default):

- ``related``: copy the row of the closest kana that is in the base vocabulary
  (:func:`hojo_jp.tokenizer.kana.related_candidates`: ホ <- ほ, ザ <- ざ, ヨ <- よ / ョ, ...).
  Pieces with no related in-vocab kana fall back to ``kana_mean``.
- ``byte_mean``: mean of the rows of the piece's UTF-8 bytes (``<0xE3><0x83><0x9B>`` for ホ),
  i.e. what the model saw for this character through byte fallback.
- ``kana_mean``: mean of all single-kana rows of the base vocabulary + N(0, noise_std) noise.

The Hojo LM ties ``lm_head`` to ``embed_tokens`` (``tie_word_embeddings: true``) and the TTS
path never reads text logits at inference, so only the input embedding needs new rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import torch

from hojo_jp.tokenizer.kana import ALL_KANA, related_candidates


class InitStrategy(str, Enum):
    RELATED = "related"
    BYTE_MEAN = "byte_mean"
    KANA_MEAN = "kana_mean"


@dataclass(frozen=True)
class RowInit:
    """How one new row was initialised (``sources`` are the pieces averaged / copied)."""

    piece: str
    token_id: int
    strategy: InitStrategy
    sources: tuple[str, ...]


class _PieceLookup(Protocol):
    def piece_to_id(self, piece: str) -> int: ...

    def unk_id(self) -> int: ...


def extend_embedding_matrix(weight: torch.Tensor, num_rows: int) -> torch.Tensor:
    """New ``[num_rows, dim]`` tensor whose first rows equal ``weight`` (new rows are zero)."""
    old = int(weight.shape[0])
    if num_rows < old:
        raise ValueError(f"num_rows={num_rows} is smaller than the current {old} rows")
    out = weight.detach().new_zeros((num_rows, int(weight.shape[1])))
    out[:old] = weight.detach()
    return out


def _source_id(sp: _PieceLookup, piece: str, base_vocab_size: int) -> int | None:
    token_id = sp.piece_to_id(piece)
    if token_id == sp.unk_id() or token_id >= base_vocab_size:
        return None
    return token_id


def initialize_new_rows(
    weight: torch.Tensor,
    sp: _PieceLookup,
    pieces: Mapping[str, int],
    strategy: InitStrategy | str = InitStrategy.RELATED,
    *,
    base_vocab_size: int | None = None,
    noise_std: float = 0.01,
    seed: int = 0,
) -> list[RowInit]:
    """Fill ``weight[id]`` for every ``piece -> id`` in ``pieces``, in place.

    ``weight`` is the (already enlarged) input-embedding matrix, a tensor or ``nn.Parameter``.
    Only rows with ids below ``base_vocab_size`` (default: the smallest new id) are used as
    sources, and only the rows listed in ``pieces`` are written.
    """
    strategy = InitStrategy(strategy)
    if not pieces:
        return []
    base = min(pieces.values()) if base_vocab_size is None else int(base_vocab_size)
    rows = int(weight.shape[0])
    for piece, token_id in pieces.items():
        if not base <= token_id < rows:
            raise ValueError(f"{piece!r}: id {token_id} is outside the new rows [{base}, {rows})")
        sp_id = sp.piece_to_id(piece)
        if sp_id != sp.unk_id() and sp_id != token_id:
            raise ValueError(f"{piece!r} has id {sp_id} in the tokenizer, not {token_id}")

    source = weight.detach().float()
    kana_ids = [i for ch in ALL_KANA if (i := _source_id(sp, ch, base)) is not None]
    if not kana_ids:
        raise ValueError("no single-kana rows in the base vocabulary")
    kana_mean = source[kana_ids].mean(dim=0)
    gen = torch.Generator().manual_seed(seed)
    ordered = sorted(pieces.items(), key=lambda kv: kv[1])
    noise = torch.randn(len(ordered), source.shape[1], generator=gen) * float(noise_std)

    report: list[RowInit] = []
    new_values: list[torch.Tensor] = []
    for k, (piece, token_id) in enumerate(ordered):
        used = strategy
        sources: tuple[str, ...] = ()
        value: torch.Tensor | None = None
        if strategy is InitStrategy.RELATED and len(piece) == 1:
            for cand in related_candidates(piece):
                cand_id = _source_id(sp, cand, base)
                if cand_id is not None:
                    value, sources = source[cand_id], (cand,)
                    break
        elif strategy is InitStrategy.BYTE_MEAN:
            byte_pieces = tuple(f"<0x{b:02X}>" for b in piece.encode("utf-8"))
            byte_ids = [_source_id(sp, p, base) for p in byte_pieces]
            if any(i is None for i in byte_ids):
                raise ValueError(f"byte pieces of {piece!r} are not in the vocabulary")
            value = source[[i for i in byte_ids if i is not None]].mean(dim=0)
            sources = byte_pieces
        if value is None:  # kana_mean, or related without a related in-vocab kana
            used = InitStrategy.KANA_MEAN
            value = kana_mean + noise[k]
            sources = ("<kana_mean>",)
        new_values.append(value)
        report.append(RowInit(piece=piece, token_id=token_id, strategy=used, sources=sources))

    index = torch.tensor([token_id for _, token_id in ordered], device=weight.device)
    with torch.no_grad():
        weight[index] = torch.stack(new_values).to(device=weight.device, dtype=weight.dtype)
    return report
