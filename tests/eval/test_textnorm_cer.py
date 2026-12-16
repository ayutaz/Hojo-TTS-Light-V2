"""Text normalization and CER definitions (CuteTTS-jp compatible + standard)."""

from __future__ import annotations

import math

import pytest

from hojo_jp.eval.cer import align, char_error, edit_distance
from hojo_jp.eval.textnorm import (
    hira_to_kata,
    kata_to_hira,
    normalize_cutetts,
    normalize_kana,
    normalize_standard,
    to_arabic_numerals,
)

# --- CuteTTS-jp `scripts/evaluate_japanese_cer.py::normalize` ---------------------------


def test_cutetts_normalize_drops_its_punct_set_including_choon() -> None:
    # NFKC first (full-width ASCII -> ASCII), then the fixed character class.
    assert normalize_cutetts("コーヒー、ください！") == "コヒください"
    assert normalize_cutetts("ＡＢＣ　１２３。") == "ABC123"
    assert normalize_cutetts("「はい」『え』(a)（b）~〜-―") == "はいえab"


def test_cutetts_normalize_keeps_symbols_outside_its_class() -> None:
    # The CuteTTS class is narrower than \p{P}\p{S}; ♪ and ★ survive. Kept on purpose.
    assert normalize_cutetts("ラ♪") == "ラ♪"


def test_standard_normalize_removes_unicode_punct_and_symbols_keeps_choon() -> None:
    assert normalize_standard("コーヒー、ください！♪") == "コーヒーください"
    assert normalize_standard("ＡＢＣ　１２３。") == "ABC123"
    # dakuten must never be stripped (Whisper remove_diacritics pitfall)
    assert normalize_standard("がぎぐげご") == "がぎぐげご"


def test_kana_conversion() -> None:
    assert hira_to_kata("きょうはいいてんき") == "キョウハイイテンキ"
    assert kata_to_hira("キョウハ、ー") == "きょうは、ー"
    assert normalize_kana("きょう は、いい てんき。") == "キョウハイイテンキ"
    assert normalize_kana("ｺｰﾋｰ") == "コーヒー"
    assert normalize_kana("コーヒー", drop_long_vowel=True) == "コヒ"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("価格は千二百八十円", "価格は1280円"),
        ("四トン", "4トン"),
        ("零三の千二百三十四", "03の1234"),
        ("二十三万人", "230000人"),
        ("一緒", "1緒"),  # both sides get the same treatment, so this is harmless
    ],
)
def test_to_arabic_numerals_matches_cutetts(text: str, expected: str) -> None:
    assert to_arabic_numerals(text) == expected


# --- edit distance / alignment ----------------------------------------------------------


def test_edit_distance_basic() -> None:
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3
    assert edit_distance("あいう", "あいう") == 0


def test_alignment_counts_match_distance() -> None:
    ops = align("あいうえお", "あいXえおか")
    kinds = [op.kind for op in ops]
    assert kinds.count("S") == 1 and kinds.count("I") == 1 and kinds.count("D") == 0
    assert sum(k != "=" for k in kinds) == edit_distance("あいうえお", "あいXえおか")
    # reconstructs both strings
    assert "".join(op.ref for op in ops) == "あいうえお"
    assert "".join(op.hyp for op in ops) == "あいXえおか"


def test_alignment_trailing_deletion_is_at_the_end() -> None:
    ops = align("きょうははれです", "きょうははれ")
    assert [op.kind for op in ops[-2:]] == ["D", "D"]


def test_char_error_values() -> None:
    r = char_error("あいうえお", "あいXえお")
    assert (r.substitutions, r.deletions, r.insertions) == (1, 0, 0)
    assert r.ref_len == 5 and r.hyp_len == 5
    assert r.value == pytest.approx(0.2)
    over = char_error("あ", "あああ")
    assert over.value == pytest.approx(2.0)  # CER can exceed 1 (runaway generation)
    assert char_error("", "あ").value is None


def test_cer_value_is_finite_or_none() -> None:
    r = char_error("abc", "abd")
    assert r.value is not None and math.isfinite(r.value)
