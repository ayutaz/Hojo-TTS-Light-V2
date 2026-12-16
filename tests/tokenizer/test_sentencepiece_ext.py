"""Extending the SentencePiece model itself (USER_DEFINED pieces appended at the end)."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
import sentencepiece as spm

from hojo_jp.tokenizer.sentencepiece_ext import (
    EXTENSION_INFO_FILE,
    extend_model_proto,
    extend_tokenizer_dir,
    load_extension_info,
    load_hf_tokenizer,
    load_model_proto,
)
from tests.tokenizer.test_kana import UPSTREAM_MISSING_HIRAGANA, UPSTREAM_MISSING_KATAKANA

ENDOFPROMPT = "<|endofprompt|>"

# D notation (片仮名＋核 ' ＋句境界 / ＋ポーズ |) and D' (^ / ]) from docs/research/mecari-frontend.md,
# plus sentences that use the kana missing upstream (ホ ヨ ザ ゼ ゾ ヤ ユ ヘ ヲ ヴ ヌ ...).
D_NOTATION_SAMPLES = (
    "キョ'ーワ/イ'ー/テ'ンキデスネ",
    "キョ]ーワ/イ]ー/テ]ンキデスネ",
    "ニセ'ン/ニ'ジュー/ロク'ネン/ジューニガツ/ジューロクニチ'ノ/ゴ'ゴ/サ'ンジ/ヨ'ンジュー/ゴ'フンニ|キオンワ/マイナス/ニ'ーテン/ゴ'ドデシタ",
    "ダ^イサンシハ]ンキノ/ウ^リアゲワ/ゼ^ンネ]ンヒ/ヒャ^クニジュッパーセント]ゾーノ/ヨ]ンオク/ゴ^センマ]ンエン",
    "ユービンバ'ンゴー/イチレ'ー/トーキョートチヨダ'ク",
    "ミヤ'ザキ/ハヤオカントクト/ハニューユズルセ'ンシュガ/シブヤクジングーマ'エデ/ア'ッタ",
    "コノホーホーワ|アノカ'タガ/カンガ'エタ/ナマビ'ールノ/セーサンホ'ーホーデス",
    "ヴァイオリンヲ/ヘ'ヤデ/ヌ'イダ/ゾ'ーキン#ヤ'ユ?",
    "ぬいぐるみを/ゆびで/ぽんと/ぼくが/おした",
)

# Text that never needs a new piece: encodings must not change at all.
UNCHANGED_SAMPLES = (
    "The next train leaves at 7:45 from platform two.",
    "下一班列车将在七点四十五分从二号站台出发。",
    "きょうはとてもいいてんきですね。",
    "コンピューターとインターネットのセキュリティ。",
    "東京駅から新幹線で大阪へ向かいました。",
    "<|im_start|>speaker<|im_end|>\ntext input:\nキョーワ\n<|endofprompt|>",
)


def _one_token_per_char(pieces: list[str], text: str) -> bool:
    if pieces and pieces[0] == "▁":  # SentencePiece dummy prefix
        pieces = pieces[1:]
    return pieces == list(unicodedata.normalize("NFKC", text))


# ---------------------------------------------------------------------------
# ModelProto level (tiny model, runs everywhere)
# ---------------------------------------------------------------------------


def test_extend_model_proto_appends_after_hf_added_tokens(tiny_tokenizer_dir: Path) -> None:
    proto = load_model_proto(tiny_tokenizer_dir / "tokenizer.model")
    n = len(proto.pieces)
    result = extend_model_proto(proto, ["ヨ", "ホ"], hf_added_tokens={ENDOFPROMPT: n})
    assert len(proto.pieces) == n  # input proto is not modified
    assert result.base_sp_size == n
    assert result.base_vocab_size == n + 1
    assert result.added == {"ヨ": n + 1, "ホ": n + 2}
    assert result.vocab_size == n + 3
    ext = result.proto
    assert [p.piece for p in ext.pieces[:n]] == [p.piece for p in proto.pieces]
    assert ext.pieces[n].piece == ENDOFPROMPT
    sp = spm.SentencePieceProcessor(model_proto=ext.SerializeToString())
    assert sp.encode("ヨホ", out_type=str) == ["▁", "ヨ", "ホ"]
    assert sp.encode("ヨホ")[1:] == [n + 1, n + 2]


def test_extend_model_proto_skips_present_and_duplicate(tiny_tokenizer_dir: Path) -> None:
    proto = load_model_proto(tiny_tokenizer_dir / "tokenizer.model")
    n = len(proto.pieces)
    result = extend_model_proto(proto, ["キ", "ヨ", "ヨ"], hf_added_tokens={ENDOFPROMPT: n})
    assert result.added == {"ヨ": n + 1}
    assert result.skipped == ("キ", "ヨ")


@pytest.mark.parametrize("bad", ["", "ﾖ", "ｶﾞ", "<|endofprompt|>"])
def test_extend_model_proto_rejects_bad_pieces(tiny_tokenizer_dir: Path, bad: str) -> None:
    proto = load_model_proto(tiny_tokenizer_dir / "tokenizer.model")
    with pytest.raises(ValueError):
        extend_model_proto(proto, [bad], hf_added_tokens={ENDOFPROMPT: len(proto.pieces)})


def test_extend_model_proto_rejects_non_contiguous_hf_tokens(tiny_tokenizer_dir: Path) -> None:
    proto = load_model_proto(tiny_tokenizer_dir / "tokenizer.model")
    with pytest.raises(ValueError):
        extend_model_proto(proto, ["ヨ"], hf_added_tokens={ENDOFPROMPT: len(proto.pieces) + 1})


# ---------------------------------------------------------------------------
# Tokenizer directory level, loaded through the official HojoSentencePieceTokenizer
# ---------------------------------------------------------------------------


def test_extend_tokenizer_dir_roundtrip_tiny(tiny_tokenizer_dir: Path, tmp_path: Path) -> None:
    base = load_hf_tokenizer(tiny_tokenizer_dir)
    n = len(base)
    dst = tmp_path / "tok"
    info = extend_tokenizer_dir(tiny_tokenizer_dir, dst)
    # Default: every kana missing from the base vocabulary, katakana first.
    for ch in ("ヨ", "ホ", "ザ", "ゾ", "ユ", "よ"):
        assert ch in info.added
    assert list(info.added.values()) == list(range(n, n + len(info.added)))
    assert info.base_vocab_size == n
    assert info.vocab_size == n + len(info.added)

    tok = load_hf_tokenizer(dst)
    assert len(tok) == info.vocab_size
    assert tok.convert_tokens_to_ids(ENDOFPROMPT) == n - 1
    ids = tok.encode("ヨホザ", add_special_tokens=False)
    assert ids[-3:] == [info.added["ヨ"], info.added["ホ"], info.added["ザ"]]
    # Half-width katakana is NFKC-normalised by SentencePiece before matching.
    assert tok.encode("ﾖﾎｻﾞ", add_special_tokens=False) == ids
    assert tok.decode(ids).strip() == "ヨホザ"
    # The tiny vocabulary lacks some kana used below; only texts without added pieces apply.
    checked = [t for t in UNCHANGED_SAMPLES if not set(t) & set(info.added)]
    assert len(checked) >= 3
    for text in checked:
        assert tok.encode(text, add_special_tokens=False) == base.encode(
            text, add_special_tokens=False
        ), text

    # Metadata is saved next to the model and reloads identically.
    assert (dst / EXTENSION_INFO_FILE).is_file()
    assert load_extension_info(dst) == info

    # save_pretrained (HF path used by training checkpoints) keeps the extension.
    resaved = tmp_path / "resaved"
    tok.save_pretrained(str(resaved))
    tok2 = load_hf_tokenizer(resaved)
    assert len(tok2) == len(tok)
    assert tok2.encode("ヨホザ<|endofprompt|>", add_special_tokens=False) == tok.encode(
        "ヨホザ<|endofprompt|>", add_special_tokens=False
    )


def test_extend_tokenizer_dir_explicit_pieces(tiny_tokenizer_dir: Path, tmp_path: Path) -> None:
    info = extend_tokenizer_dir(tiny_tokenizer_dir, tmp_path / "tok", pieces=["ヨ"])
    assert list(info.added) == ["ヨ"]
    meta = json.loads((tmp_path / "tok" / EXTENSION_INFO_FILE).read_text(encoding="utf-8"))
    assert meta["added"] == {"ヨ": info.added["ヨ"]}


def test_extend_tokenizer_dir_refuses_to_overwrite_source(tiny_tokenizer_dir: Path) -> None:
    with pytest.raises(ValueError):
        extend_tokenizer_dir(tiny_tokenizer_dir, tiny_tokenizer_dir)


# ---------------------------------------------------------------------------
# Published tokenizer (skipped when the snapshot is not downloaded)
# ---------------------------------------------------------------------------


def test_published_tokenizer_extension(hf_snapshot_dir: Path, tmp_path: Path) -> None:
    from model.tts.core import tokenization  # official inference loader

    src = hf_snapshot_dir / "tokenizer"
    base = tokenization.build_tokenizer(str(src), 2048)
    assert len(base) == 16385

    dst = tmp_path / "tok"
    info = extend_tokenizer_dir(src, dst)
    assert info.base_vocab_size == 16385
    assert len(info.added) == 43
    assert "".join(info.added) == UPSTREAM_MISSING_KATAKANA + UPSTREAM_MISSING_HIRAGANA
    assert min(info.added.values()) == 16385
    assert info.vocab_size == 16385 + 43

    tok = tokenization.build_tokenizer(str(dst), 2048)  # same call as utils/infer_qwtts_rvq.py
    assert len(tok) == info.vocab_size
    assert tok.convert_tokens_to_ids(ENDOFPROMPT) == 16384
    byte_ids = set(range(15, 271))  # <0x00>..<0xFF>
    for text in D_NOTATION_SAMPLES:
        pieces = tok.tokenize(text)
        ids = tok.encode(text, add_special_tokens=False)
        assert not byte_ids.intersection(ids), (text, pieces)
        assert _one_token_per_char(pieces, text), (text, pieces)
    for text in UNCHANGED_SAMPLES:
        assert tok.encode(text, add_special_tokens=False) == base.encode(
            text, add_special_tokens=False
        ), text
    # Every original piece keeps its id.
    for i in range(16384):
        assert tok.convert_ids_to_tokens(i) == base.convert_ids_to_tokens(i)
    # Accent / boundary symbols used by the D / D' notations are single in-vocab pieces.
    for sym in ("'", "/", "|", "^", "]", "#", "?"):
        assert tok.sp_model.piece_to_id(sym) != tok.sp_model.unk_id(), sym
