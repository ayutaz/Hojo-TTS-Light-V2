"""Optional re-use of the untrained reserved ids 6..14 (off by default)."""

from __future__ import annotations

from pathlib import Path

import pytest

from hojo_jp.tokenizer.reserved import (
    RESERVED_TOKEN_IDS,
    ReservedTokenConfig,
    apply_reserved_tokens,
)
from hojo_jp.tokenizer.sentencepiece_ext import (
    extend_tokenizer_dir,
    load_extension_info,
    load_hf_tokenizer,
    load_model_proto,
)


def test_reserved_ids() -> None:
    assert RESERVED_TOKEN_IDS == tuple(range(6, 15))


def test_default_config_is_disabled(tiny_tokenizer_dir: Path) -> None:
    cfg = ReservedTokenConfig()
    assert not cfg.enabled
    proto = load_model_proto(tiny_tokenizer_dir / "tokenizer.model")
    before = [p.piece for p in proto.pieces]
    assert apply_reserved_tokens(proto, cfg) == {}
    assert [p.piece for p in proto.pieces] == before


def test_assign_reserved_symbols(tiny_tokenizer_dir: Path, tmp_path: Path) -> None:
    base = load_hf_tokenizer(tiny_tokenizer_dir)
    cfg = ReservedTokenConfig(assignments={6: "↑", 7: "↓"})
    assert cfg.enabled
    info = extend_tokenizer_dir(tiny_tokenizer_dir, tmp_path / "tok", pieces=["ヨ"], reserved=cfg)
    assert info.reserved == {"↑": 6, "↓": 7}
    assert load_extension_info(tmp_path / "tok").reserved == {"↑": 6, "↓": 7}
    tok = load_hf_tokenizer(tmp_path / "tok")
    assert len(tok) == len(base) + 1  # reserved ids add no rows
    ids = tok.encode("キ↑ヨ↓", add_special_tokens=False)
    assert ids[-4:] == [tok.convert_tokens_to_ids("キ"), 6, info.added["ヨ"], 7]
    assert tok.convert_ids_to_tokens(6) == "↑"


@pytest.mark.parametrize(
    "assignments",
    [
        {4: "↑"},  # <|im_start|> is used by the prompt
        {15: "↑"},  # byte piece
        {6: "キ"},  # already in the vocabulary
        {6: "ﾖ"},  # changed by NFKC
        {6: ""},
        {6: "↑", 7: "↑"},  # duplicate symbol
    ],
)
def test_invalid_assignments(tiny_tokenizer_dir: Path, assignments: dict[int, str]) -> None:
    proto = load_model_proto(tiny_tokenizer_dir / "tokenizer.model")
    with pytest.raises(ValueError):
        apply_reserved_tokens(proto, ReservedTokenConfig(assignments=assignments))
