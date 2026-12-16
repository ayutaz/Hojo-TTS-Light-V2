"""Katakana normalization, mora splitting and kana -> phoneme conversion (no pymecari)."""

from __future__ import annotations

import pytest

from hojo_jp.text.kana import kana_to_phonemes, normalize_kana, split_moras


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("きょー", "キョー"),  # hiragana -> katakana
        ("ｷｮｰ", "キョー"),  # half-width katakana (NFKC)
        ("テ〜ブル", "テーブル"),  # wave dash after kana -> long vowel
        ("テ～", "テー"),
        ("ラ-メン", "ラーメン"),  # ASCII hyphen after kana -> long vowel
        ("ヴァイオリン", "バイオリン"),  # ヴ -> バ行 (Mecari's own prons do the same)
        ("ヴ", "ブ"),
        ("ヴュ", "ビュ"),
        ("ゔぇ", "ベ"),
        ("ヲ", "オ"),
        ("ヰヱ", "イエ"),
        ("ヵヶ", "カケ"),
        ("ッキャンョ", "ッキャンョ"),  # small kana are kept as they are
        ("ABC123", ""),  # non-kana characters are dropped
        ("キョー、ワ", "キョーワ"),
        ("", ""),
    ],
)
def test_normalize_kana(raw: str, expected: str) -> None:
    assert normalize_kana(raw) == expected


def test_leading_long_vowel_variant_is_not_a_long_vowel() -> None:
    # "-" with no kana before it is not a long vowel; it is dropped like other symbols.
    assert normalize_kana("-ア") == "ア"


@pytest.mark.parametrize(
    ("kana", "moras"),
    [
        ("キョーワ", ["キョ", "ー", "ワ"]),
        ("ッキャ", ["ッ", "キャ"]),
        ("ンャ", ["ン", "ャ"]),  # no yoon after ン
        ("ーァ", ["ー", "ァ"]),
        ("ファイル", ["ファ", "イ", "ル"]),
        ("ァィ", ["ァ", "ィ"]),  # a small kana does not take another small kana
        ("", []),
    ],
)
def test_split_moras(kana: str, moras: list[str]) -> None:
    assert split_moras(kana) == moras


@pytest.mark.parametrize(
    ("kana", "phonemes"),
    [
        ("キョーワ", ["ky", "o", "o", "w", "a"]),
        ("テンキ", ["t", "e", "N", "k", "i"]),
        ("イッタ", ["i", "cl", "t", "a"]),
        ("シャチョー", ["sh", "a", "ch", "o", "o"]),
        ("フィルム", ["f", "i", "r", "u", "m", "u"]),
        ("ティー", ["t", "i", "i"]),
        ("ー", []),  # a long vowel with nothing before it has no phoneme
        ("ツァ", ["ts", "a"]),
    ],
)
def test_kana_to_phonemes(kana: str, phonemes: list[str]) -> None:
    assert kana_to_phonemes(kana) == phonemes


def test_kana_to_phonemes_accepts_hiragana() -> None:
    assert kana_to_phonemes("とーきょー") == ["t", "o", "o", "ky", "o", "o"]
