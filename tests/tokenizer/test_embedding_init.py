"""Initialisation of the new text-embedding rows."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest
import sentencepiece as spm
import torch

from hojo_jp.tokenizer import kana
from hojo_jp.tokenizer.embedding_init import (
    InitStrategy,
    extend_embedding_matrix,
    initialize_new_rows,
)
from hojo_jp.tokenizer.sentencepiece_ext import TokenizerExtension, extend_tokenizer_dir

DIM = 8


class TinyExt(NamedTuple):
    info: TokenizerExtension
    sp: spm.SentencePieceProcessor
    base: torch.Tensor
    weight: torch.Tensor


@pytest.fixture()
def tiny_ext(tiny_tokenizer_dir: Path, tmp_path: Path) -> TinyExt:
    info = extend_tokenizer_dir(tiny_tokenizer_dir, tmp_path / "tok")
    sp = spm.SentencePieceProcessor(model_file=str(tmp_path / "tok" / "tokenizer.model"))
    gen = torch.Generator().manual_seed(0)
    base = torch.randn(info.base_vocab_size, DIM, generator=gen)
    weight = extend_embedding_matrix(base, info.vocab_size)
    return TinyExt(info, sp, base, weight)


def _row(weight: torch.Tensor, sp: spm.SentencePieceProcessor, piece: str) -> torch.Tensor:
    return weight[sp.piece_to_id(piece)]


def test_extend_embedding_matrix_keeps_rows() -> None:
    base = torch.randn(5, DIM).to(torch.bfloat16)
    out = extend_embedding_matrix(base, 8)
    assert out.shape == (8, DIM) and out.dtype == torch.bfloat16
    assert torch.equal(out[:5], base)
    with pytest.raises(ValueError):
        extend_embedding_matrix(base, 4)


def test_related_strategy(tiny_ext: TinyExt) -> None:
    info, sp, base, weight = tiny_ext
    report = {r.piece: r for r in initialize_new_rows(weight, sp, info.added, InitStrategy.RELATED)}
    # ザ <- ざ (hiragana counterpart is in the tiny vocab)
    assert report["ザ"].sources == ("ざ",)
    assert torch.equal(_row(weight, sp, "ザ"), _row(weight, sp, "ざ"))
    # ヨ: よ is missing as well -> small ョ
    assert report["ヨ"].sources == ("ョ",)
    assert torch.equal(_row(weight, sp, "ヨ"), _row(weight, sp, "ョ"))
    # ホ: ほ is in the tiny vocab
    assert report["ホ"].sources == ("ほ",)
    assert report["ホ"].strategy is InitStrategy.RELATED
    # Existing rows are untouched.
    assert torch.equal(weight[: info.base_vocab_size], base)


def test_related_strategy_falls_back_to_kana_mean(tiny_ext: TinyExt) -> None:
    info, sp, _, weight = tiny_ext
    new_id = info.vocab_size - 1
    [report] = initialize_new_rows(
        weight, sp, {"〆": new_id}, InitStrategy.RELATED, base_vocab_size=new_id, noise_std=0.0
    )
    assert report.strategy is InitStrategy.KANA_MEAN
    expected = _kana_mean(weight, sp, new_id)
    torch.testing.assert_close(weight[new_id], expected)


def _kana_mean(weight: torch.Tensor, sp: spm.SentencePieceProcessor, limit: int) -> torch.Tensor:
    ids = [i for i in range(limit) if sp.id_to_piece(i) in set(kana.ALL_KANA)]
    assert len(ids) > 20
    return weight[ids].float().mean(dim=0)


def test_byte_mean_strategy(tiny_ext: TinyExt) -> None:
    info, sp, _, weight = tiny_ext
    initialize_new_rows(weight, sp, info.added, InitStrategy.BYTE_MEAN)
    byte_rows = [_row(weight, sp, p) for p in ("<0xE3>", "<0x83>", "<0xA8>")]  # ヨ in UTF-8
    torch.testing.assert_close(_row(weight, sp, "ヨ"), torch.stack(byte_rows).mean(dim=0))


def test_kana_mean_strategy_noise_and_seed(tiny_ext: TinyExt) -> None:
    info, sp, _, weight = tiny_ext
    ids = list(info.added.values())
    mean = _kana_mean(weight, sp, info.base_vocab_size)

    initialize_new_rows(weight, sp, info.added, "kana_mean", noise_std=0.0)
    for i in ids:
        torch.testing.assert_close(weight[i], mean)

    initialize_new_rows(weight, sp, info.added, InitStrategy.KANA_MEAN, noise_std=0.01, seed=1)
    first = weight[ids].clone()
    assert not torch.allclose(first[0], first[1])  # rows differ thanks to the noise
    assert (first - mean).abs().max() < 0.1
    initialize_new_rows(weight, sp, info.added, InitStrategy.KANA_MEAN, noise_std=0.01, seed=1)
    assert torch.equal(weight[ids], first)
    initialize_new_rows(weight, sp, info.added, InitStrategy.KANA_MEAN, noise_std=0.01, seed=2)
    assert not torch.equal(weight[ids], first)


def test_bfloat16_weight(tiny_ext: TinyExt) -> None:
    info, sp, _, weight = tiny_ext
    w = weight.to(torch.bfloat16)
    initialize_new_rows(w, sp, info.added, InitStrategy.RELATED)
    assert w.dtype == torch.bfloat16
    assert torch.equal(_row(w, sp, "ザ"), _row(w, sp, "ざ"))


def test_refuses_to_overwrite_existing_rows(tiny_ext: TinyExt) -> None:
    info, sp, _, weight = tiny_ext
    with pytest.raises(ValueError):
        initialize_new_rows(weight, sp, {"キ": 5}, InitStrategy.RELATED)
    with pytest.raises(ValueError):
        initialize_new_rows(weight, sp, {"ヨ": info.vocab_size}, InitStrategy.RELATED)
    with pytest.raises(ValueError):
        initialize_new_rows(weight, sp, info.added, "nearest")


def test_parameter_with_grad_is_updated_in_place(tiny_ext: TinyExt) -> None:
    info, sp, _, weight = tiny_ext
    emb = torch.nn.Embedding.from_pretrained(weight.clone(), freeze=False)
    initialize_new_rows(emb.weight, sp, info.added, InitStrategy.RELATED)
    assert emb.weight.requires_grad
    assert torch.equal(_row(emb.weight.detach(), sp, "ザ"), _row(emb.weight.detach(), sp, "ざ"))
