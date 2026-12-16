"""Reading (Kana) CER and per-row text metrics."""

from __future__ import annotations

import pytest

from hojo_jp.eval.metrics import score_text
from hojo_jp.eval.reading import available_converters, get_reading_converter


def _fake_reader(text: str) -> str:
    # A tiny deterministic "kana converter" for CI (no pyopenjtalk there).
    table = {"今日": "きょう", "天気": "てんき", "キョウ": "きょう", "テンキ": "てんき"}
    for k, v in table.items():
        text = text.replace(k, v)
    return text


def test_score_text_reports_all_definitions() -> None:
    row = score_text("今日は天気です。", "キョウはテンキです", reading=_fake_reader)
    # Surface CER counts the kana/kanji spelling difference as errors ...
    assert row["cer"] == pytest.approx(6 / 7)
    # ... the reading CER does not (both sides go through the same converter).
    assert row["cer_reading"] == pytest.approx(0.0)
    assert row["cer_numeric"] == pytest.approx(row["cer"])
    assert "cer_std" in row and row["ref_len"] == 7


def test_cer_numeric_ignores_numeral_spelling() -> None:
    row = score_text("価格は千二百八十円です", "価格は1280円です", reading=None)
    assert row["cer"] > 0
    assert row["cer_numeric"] == pytest.approx(0.0)
    assert row["cer_reading"] is None  # no converter -> not computed


def test_kana_cer_against_verified_reading() -> None:
    row = score_text(
        "今日は天気です。",
        "今日は天気です",
        reading=None,
        kana_hypothesis="きょうわてんきです",
        reference_kana="キョウワテンキデス",
    )
    assert row["kana_cer"] == pytest.approx(0.0)


def test_unknown_converter_raises() -> None:
    with pytest.raises(KeyError):
        get_reading_converter("nope")
    assert "pyopenjtalk_cutetts" in available_converters()


def test_cutetts_reading_form_matches_upstream_doctest() -> None:
    pytest.importorskip("pyopenjtalk")
    conv = get_reading_converter("pyopenjtalk_cutetts")
    # Examples from CuteTTS-jp src/cutetts/training/yomi.py::reading_form
    assert conv("楓寺の御先様") == "かえでてらのごさきさま"
    assert conv("カエデテラの御先様") == "かえでてらのごさきさま"
    assert conv("、。") == ""


def test_katakana_converters() -> None:
    pytest.importorskip("pyopenjtalk")
    conv = get_reading_converter("pyopenjtalk")
    assert conv("今日はいい天気。") == "キョウハイイテンキ"
