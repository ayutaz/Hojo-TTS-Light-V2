"""Kana inventory, coverage audit and related-character candidates."""

from __future__ import annotations

from pathlib import Path

import sentencepiece as spm

from hojo_jp.tokenizer import kana

# Published Hojo-TTS-Light V2 tokenizer (snapshot 5a9774b): kana that fall back to bytes.
UPSTREAM_MISSING_KATAKANA = "ゥォザゼゾヂヅヌヘホヤユヨヮヰヱヲヴヵヶヷヸヹヺ"
UPSTREAM_MISSING_HIRAGANA = "ぃぅぉぢづぬぴぷぺぼぽゅゆゎゐゑゔゕゖ"


def _sp(tok_dir: Path) -> spm.SentencePieceProcessor:
    return spm.SentencePieceProcessor(model_file=str(tok_dir / "tokenizer.model"))


def test_kana_inventories() -> None:
    assert len(kana.KATAKANA) == 91
    assert kana.KATAKANA[0] == "ァ"
    for ch in ("ヴ", "ヶ", "ヺ", "ー"):
        assert ch in kana.KATAKANA
    assert "・" not in kana.KATAKANA
    assert len(kana.HIRAGANA) == 86
    assert kana.HIRAGANA[0] == "ぁ" and kana.HIRAGANA[-1] == "ゖ"
    assert kana.ALL_KANA == kana.KATAKANA + kana.HIRAGANA
    assert len(set(kana.ALL_KANA)) == len(kana.ALL_KANA)


def test_audit_chars_on_tiny_model(tiny_tokenizer_dir: Path) -> None:
    sp = _sp(tiny_tokenizer_dir)
    cov = {c.char: c for c in kana.audit_chars(sp, "ヨキ")}
    assert not cov["ヨ"].in_vocab
    assert cov["ヨ"].uses_byte_fallback
    assert cov["ヨ"].pieces == ("<0xE3>", "<0x83>", "<0xA8>")
    assert cov["ヨ"].num_tokens == 3
    assert cov["キ"].in_vocab
    assert not cov["キ"].uses_byte_fallback
    assert cov["キ"].pieces == ("キ",)
    assert cov["キ"].token_ids == (sp.piece_to_id("キ"),)


def test_missing_chars_on_tiny_model(tiny_tokenizer_dir: Path) -> None:
    missing = kana.missing_chars(_sp(tiny_tokenizer_dir))
    for ch in ("ヨ", "ホ", "ザ", "ゾ", "ユ", "よ"):
        assert ch in missing
    assert "キ" not in missing
    # Katakana first, then hiragana, each in code-point order.
    assert missing == [c for c in kana.ALL_KANA if c in set(missing)]


def test_missing_kana_on_published_tokenizer(hf_snapshot_dir: Path) -> None:
    sp = _sp(hf_snapshot_dir / "tokenizer")
    coverage = kana.audit_chars(sp, kana.ALL_KANA)
    missing_kata = "".join(c.char for c in coverage if not c.in_vocab and c.char in kana.KATAKANA)
    missing_hira = "".join(c.char for c in coverage if not c.in_vocab and c.char in kana.HIRAGANA)
    assert missing_kata == UPSTREAM_MISSING_KATAKANA
    assert missing_hira == UPSTREAM_MISSING_HIRAGANA
    for c in coverage:
        if c.in_vocab:
            assert c.num_tokens == 1 and not c.uses_byte_fallback, c
        else:
            assert c.num_tokens == 3 and c.uses_byte_fallback, c


def test_related_candidates_order() -> None:
    # Other-script counterpart first, then size variant / base (清音) / voiced siblings.
    assert kana.related_candidates("ザ")[:2] == ("ざ", "サ")
    assert kana.related_candidates("ョ")[:2] == ("ょ", "ヨ")
    assert kana.related_candidates("ヨ")[:2] == ("よ", "ョ")
    assert kana.related_candidates("ホ")[:3] == ("ほ", "ボ", "ポ")
    assert kana.related_candidates("ヲ")[:2] == ("を", "オ")
    assert kana.related_candidates("ヂ")[:3] == ("ぢ", "ジ", "チ")
    assert kana.related_candidates("ヴ")[:2] == ("ゔ", "ウ")
    assert kana.related_candidates("ぽ")[:3] == ("ポ", "ほ", "ぼ")
    # Second hop: ヸ -> ヰ (no hiragana counterpart) -> ゐ / イ.
    assert kana.related_candidates("ヸ")[:3] == ("ヰ", "ゐ", "イ")
    assert "ヌ" not in kana.related_candidates("ヌ")
    assert kana.related_candidates("〆") == ()


def test_related_candidates_resolve_on_published_tokenizer(hf_snapshot_dir: Path) -> None:
    """Every missing kana except ヌ/ぬ has a related in-vocab row."""
    sp = _sp(hf_snapshot_dir / "tokenizer")
    unresolved = [
        ch
        for ch in kana.missing_chars(sp)
        if not any(sp.piece_to_id(c) != sp.unk_id() for c in kana.related_candidates(ch))
    ]
    assert unresolved == ["ヌ", "ぬ"]
