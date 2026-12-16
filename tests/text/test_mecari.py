"""Tests that run Mecari through pymecari.

Skipped when pymecari is not importable (CI, Windows) or the model is not cached.
On a Mac with the model cache elsewhere, run with ``PYMECARI_CACHE_DIR=<cache>``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hojo_jp.text import Analysis, read_jsonl, render
from hojo_jp.text.kana import kana_to_phonemes, normalize_kana, split_moras

GOLDEN = Path(__file__).parent / "fixtures" / "mecari_golden.jsonl"
EXPECTED = Path(__file__).parent / "fixtures" / "mecari_golden_expected.json"


def test_analyze_basic(mecari: Any) -> None:
    a = mecari.analyze("今日はいい天気ですね。")
    assert a.text == "今日はいい天気ですね。"
    assert a.frontend.name == "mecari"
    assert a.frontend.model == "prons_pitch"
    assert a.frontend.sha256 is not None and len(a.frontend.sha256) == 64
    assert render(a, "D") == "キョ'ーワ/イ'ー/テ'ンキデスネ。"


def test_analyze_edge_inputs(mecari: Any) -> None:
    assert mecari.analyze("").tokens == ()
    assert render(mecari.analyze("！？。、"), "D") == ""
    assert render(mecari.analyze("Hello world"), "C") == "ハローワールド"


def test_control_characters_keep_offsets(mecari: Any) -> None:
    a = mecari.analyze("今日は\nいい天気")
    assert a.text == "今日は\nいい天気"
    for t in a.tokens:
        assert a.text[t.start : t.end] == t.surface


def test_module_level_analyze_uses_overrides(mecari: Any) -> None:
    from hojo_jp.text import Override

    a = mecari.analyze("弾くのが好き", overrides=[Override(surface="弾く", pron="ひく", accent=0)])
    assert render(a, "C").startswith("ヒクノガ")


def test_phrases_match_pymecari(mecari: Any) -> None:
    import pymecari
    from pymecari import phonemes as pm_phonemes

    an = mecari.analyzer
    for a in read_jsonl(GOLDEN):
        ours = [(p.moras, p.accent) for p in a.accent_phrases()]
        ref = an.analyze(a.text).accent_phrases
        theirs = [(tuple(normalize_kana(m) for m in p.moras), p.accent_type) for p in ref]
        assert ours == theirs, a.text
        # mora splitting and phonemes agree with pymecari
        for t in ref:
            assert split_moras(normalize_kana(t.pron)) == [
                normalize_kana(m) for m in pymecari.split_moras(t.pron)
            ]
            assert kana_to_phonemes(t.pron) == pm_phonemes.kana_to_phonemes(t.pron)


def test_golden_fixture_is_current(mecari: Any) -> None:
    """The saved analyses equal a fresh analysis (detects model / binding drift)."""
    for saved in read_jsonl(GOLDEN):
        fresh = mecari.analyze(saved.text, utt_id=saved.utt_id)
        assert [t.to_dict() for t in fresh.tokens] == [t.to_dict() for t in saved.tokens]
        assert fresh.frontend.sha256 == saved.frontend.sha256


@pytest.mark.parametrize("style", ["A", "B", "C", "D", "E", "F"])
def test_golden_render(style: str) -> None:
    """Snapshot of render() on the saved analyses. Runs without pymecari."""
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    analyses: list[Analysis] = list(read_jsonl(GOLDEN))
    got = {a.utt_id: render(a, style) for a in analyses}
    assert got == {k: v[style] for k, v in expected.items()}


def test_training_and_inference_paths_agree_with_mecari(mecari: Any, tmp_path: Path) -> None:
    """Training: analyze -> JSONL -> load -> render. Inference: analyze -> render."""
    from hojo_jp.text import render_tagged, write_jsonl

    texts = [a.text for a in read_jsonl(GOLDEN)]
    path = tmp_path / "train.jsonl"
    write_jsonl(path, (mecari.analyze(t) for t in texts))
    for style in ["C", "D", "E", "F"]:
        train = [render_tagged(a, style) for a in read_jsonl(path)]
        infer = [render_tagged(mecari.analyze(t), style) for t in texts]
        assert train == infer
