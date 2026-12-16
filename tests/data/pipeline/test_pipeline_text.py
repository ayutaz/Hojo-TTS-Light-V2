"""Tests of the text analysis stage (hojo_jp.data.pipeline.text).

Every test runs without pymecari / Mecari models: the analyzer is either the built-in
simple one or a fake. The test that uses the real hojo_jp.text frontend is ``slow`` and
skips when the Mecari model is not cached.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from hojo_jp.data.pipeline.text import (
    DEFAULT_MAX_SECONDS_PER_CHAR,
    HojoTextAnalyzer,
    SimpleAnalyzer,
    TextConfig,
    TextStage,
    build_analyzer,
    count_chars,
    reading_from_analysis_dict,
    simple_reading,
    strip_symbols,
    to_hiragana,
)
from hojo_jp.data.pipeline.types import Item

SR = 24_000

# The "kyou" record of tests/text/fixtures/handmade.json (the Analysis.to_dict layout).
KYOU: dict[str, Any] = {
    "schema": 1,
    "id": None,
    "text": "今日はいい天気ですね。",
    "normalized_text": "今日はいい天気ですね。",
    "frontend": {"name": "mecari", "model": "prons_pitch"},
    "tokens": [
        {
            "surface": "今日",
            "start": 0,
            "end": 2,
            "reading": "きょう",
            "parts": [{"pron": "きょー", "phrase": 0, "accent": 1}],
        },
        {
            "surface": "は",
            "start": 2,
            "end": 3,
            "reading": "は",
            "parts": [{"pron": "わ", "phrase": 0, "accent": 0}],
        },
        {
            "surface": "いい",
            "start": 3,
            "end": 5,
            "reading": "いい",
            "parts": [{"pron": "いー", "phrase": 1, "accent": 1}],
        },
        {
            "surface": "天気",
            "start": 5,
            "end": 7,
            "reading": "てんき",
            "parts": [{"pron": "てんき", "phrase": 2, "accent": 1}],
        },
        {
            "surface": "です",
            "start": 7,
            "end": 9,
            "reading": "です",
            "parts": [{"pron": "です", "phrase": 2, "accent": 0}],
        },
        {
            "surface": "ね",
            "start": 9,
            "end": 10,
            "reading": "ね",
            "parts": [{"pron": "ね", "phrase": 2, "accent": 0}],
        },
        {
            "surface": "。",
            "start": 10,
            "end": 11,
            "reading": "",
            "parts": [{"pron": "sil-m", "special": True}],
        },
    ],
    "overrides": [],
}


def make_item(text: str, seconds: float = 2.0, text_source: str = "script") -> Item:
    return Item(
        source="test",
        utt_id=f"u{abs(hash((text, seconds))) % 10_000}",
        speaker_key="spk",
        text=text,
        text_source=text_source,
        audio=np.zeros(int(seconds * SR), dtype=np.float32),
        sample_rate=SR,
    )


class FakeAnalysis:
    def __init__(self, d: Mapping[str, Any]) -> None:
        self.d = dict(d)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.d)


def fake_analyze(text: str) -> FakeAnalysis:
    if text == KYOU["text"]:
        return FakeAnalysis(KYOU)
    if text == "boom":
        raise RuntimeError("frontend crashed")
    # One token per kana character, reading = the character.
    tokens = [
        {"surface": c, "start": i, "end": i + 1, "reading": c, "parts": [{"pron": c, "phrase": 0}]}
        for i, c in enumerate(text)
    ]
    return FakeAnalysis({"text": text, "tokens": tokens})


def fake_hojo_analyzer() -> HojoTextAnalyzer:
    return HojoTextAnalyzer(analyze_fn=fake_analyze)


# -- helpers -------------------------------------------------------------------------


def test_to_hiragana() -> None:
    assert to_hiragana("カエデテラ") == "かえでてら"
    assert to_hiragana("コーヒー") == "こーひー"  # long vowel mark is kept
    assert to_hiragana("漢字") == "漢字"


def test_strip_symbols_matches_cutetts_set_and_more() -> None:
    # CuteTTS evaluate_japanese_cer._PUNCT (after NFKC), incl. spaces.
    assert strip_symbols("本当に？　すごい！信じられない…。") == "本当にすごい信じられない"
    assert strip_symbols("「はい」『いいえ』(そう)（です）") == "はいいいえそうです"
    assert strip_symbols("a-b~c〜d―e・f,g.h") == "abcdefgh"
    # Beyond CuteTTS: any Unicode punctuation / symbol.
    assert strip_symbols("やった♪☆【完】") == "やった完"
    # The long vowel mark is NOT removed by strip_symbols (it is a letter, Lm).
    assert strip_symbols("ラーメン") == "ラーメン"


def test_count_chars_excludes_symbols_and_spaces() -> None:
    assert count_chars("今日は、いい天気。") == 7
    assert count_chars("……！？") == 0
    assert count_chars("ラーメン") == 4


def test_simple_reading() -> None:
    assert simple_reading("ラーメン、ください！") == "らーめんください"
    assert simple_reading("ｶﾀｶﾅ") == "かたかな"  # NFKC half width
    assert simple_reading("今日はいい天気") is None  # kanji left
    assert simple_reading("OKです") is None  # latin left
    assert simple_reading("。。。") == ""


def test_reading_from_analysis_dict_prefers_token_readings() -> None:
    assert reading_from_analysis_dict(KYOU) == "きょうはいいてんきですね"


def test_reading_from_analysis_dict_falls_back_to_pron() -> None:
    d = json.loads(json.dumps(KYOU))
    d["tokens"][0]["reading"] = None  # one token without a reading -> use pron for all
    assert reading_from_analysis_dict(d) == "きょーわいーてんきですね"


def test_reading_from_analysis_dict_handles_katakana_pron() -> None:
    d = {"tokens": [{"surface": "犬", "parts": [{"pron": "イヌ", "phrase": 0}]}]}
    assert reading_from_analysis_dict(d) == "いぬ"


# -- config --------------------------------------------------------------------------


def test_config_defaults() -> None:
    c = TextConfig()
    assert c.enabled is True
    assert c.analyzer == "auto"
    assert c.max_seconds_per_char == DEFAULT_MAX_SECONDS_PER_CHAR == 0.40
    assert c.min_seconds_per_char is not None and 0 < c.min_seconds_per_char < 0.1


def test_config_from_mapping() -> None:
    c = TextConfig.from_mapping({"max_seconds_per_char": 0.5, "min_seconds_per_char": None})
    assert c.max_seconds_per_char == 0.5
    assert c.min_seconds_per_char is None
    with pytest.raises(ValueError, match="unknown"):
        TextConfig.from_mapping({"max_second_per_char": 0.5})
    with pytest.raises(ValueError):
        TextConfig.from_mapping({"analyzer": "nope"})
    with pytest.raises(ValueError):
        TextConfig.from_mapping({"length_unit": "words"})


# -- analyzer selection --------------------------------------------------------------


def test_build_analyzer_simple() -> None:
    a = build_analyzer("simple")
    assert isinstance(a, SimpleAnalyzer)
    assert a.name == "simple"


def test_build_analyzer_auto_without_hojo_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "hojo_jp.text", None)  # import fails
    a = build_analyzer("auto")
    assert a.name == "simple"


def test_build_analyzer_auto_when_frontend_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    mod = types.ModuleType("hojo_jp.text")

    def broken(text: str) -> Any:
        raise RuntimeError("model not cached")

    mod.analyze = broken  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hojo_jp.text", mod)
    assert build_analyzer("auto").name == "simple"
    with pytest.raises(RuntimeError, match="hojo_text"):
        build_analyzer("hojo_text")


def test_build_analyzer_auto_uses_hojo_text_when_it_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    mod = types.ModuleType("hojo_jp.text")
    mod.analyze = fake_analyze  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hojo_jp.text", mod)
    a = build_analyzer("auto")
    assert a.name == "hojo_text"
    assert a.reading(a.analyze(KYOU["text"])) == "きょうはいいてんきですね"


# -- stage ---------------------------------------------------------------------------


def run(stage: TextStage, *items: Item) -> None:
    stage.process(list(items))


def test_stage_with_hojo_analyzer_fills_analysis_and_reading() -> None:
    stage = TextStage(TextConfig(), analyzer=fake_hojo_analyzer())
    assert stage.name == "text"
    item = make_item(KYOU["text"], seconds=2.0)
    run(stage, item)
    assert not item.rejected
    assert item.reading == "きょうはいいてんきですね"
    assert item.text_analysis is not None
    json.dumps(item.text_analysis)  # JSON-serializable
    assert item.text_analysis["tokens"][0]["surface"] == "今日"
    assert item.metrics["text.analyzer"] == "hojo_text"
    assert item.metrics["text.num_chars"] == 10
    assert item.metrics["text.seconds_per_char"] == pytest.approx(2.0 / 10)
    d = item.decisions[-1]
    assert d.ok and d.stage == "text" and d.detail["analyzer"] == "hojo_text"


def test_stage_simple_analyzer_kana_text() -> None:
    stage = TextStage(TextConfig(), analyzer=SimpleAnalyzer())
    item = make_item("ラーメン、ください！", seconds=1.5)
    run(stage, item)
    assert not item.rejected
    assert item.text_analysis is None
    assert item.reading == "らーめんください"
    assert item.metrics["text.analyzer"] == "simple"
    assert item.metrics["text.has_reading"] is True


def test_stage_simple_analyzer_kanji_text_has_no_reading() -> None:
    stage = TextStage(TextConfig(), analyzer=SimpleAnalyzer())
    item = make_item("今日はいい天気ですね。", seconds=2.0)
    run(stage, item)
    assert not item.rejected  # no reading is not a reason to drop the utterance
    assert item.reading is None
    assert item.text_analysis is None
    assert item.metrics["text.has_reading"] is False


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "empty_text"),
        ("   　", "empty_text"),
        ("……！？", "no_lexical_content"),
        ("♪", "no_lexical_content"),
    ],
)
def test_stage_rejects_empty_and_symbol_only(text: str, reason: str) -> None:
    stage = TextStage(TextConfig(), analyzer=fake_hojo_analyzer())
    item = make_item(text)
    run(stage, item)
    assert item.rejected
    rej = item.rejection
    assert rej is not None and rej.stage == "text" and rej.reason == reason


def test_stage_rejects_analysis_failure() -> None:
    stage = TextStage(TextConfig(), analyzer=fake_hojo_analyzer())
    item = make_item("boom")
    ok = make_item("あいう", seconds=0.5)
    run(stage, item, ok)
    rej = item.rejection
    assert rej is not None and rej.reason == "analysis_failed"
    assert "frontend crashed" in rej.detail["error"]
    assert not ok.rejected  # one failure does not affect the batch


def test_stage_rejects_too_slow_for_text() -> None:
    # 5 chars in 10 s = 2.0 s/char > 0.40 (the text was cut, CuteTTS-jp S1 failure).
    stage = TextStage(TextConfig(), analyzer=SimpleAnalyzer())
    item = make_item("あいうえお", seconds=10.0)
    run(stage, item)
    rej = item.rejection
    assert rej is not None and rej.reason == "text_audio_length_mismatch"
    assert rej.detail["seconds_per_char"] == pytest.approx(2.0)
    assert rej.detail["bound"] == "max"


def test_stage_rejects_too_fast_for_text() -> None:
    stage = TextStage(TextConfig(min_seconds_per_char=0.05), analyzer=SimpleAnalyzer())
    item = make_item("あ" * 40, seconds=1.0)  # 0.025 s/char
    run(stage, item)
    rej = item.rejection
    assert rej is not None and rej.reason == "text_audio_length_mismatch"
    assert rej.detail["bound"] == "min"


def test_stage_length_check_skips_short_texts_and_can_be_disabled() -> None:
    stage = TextStage(TextConfig(min_chars_for_ratio=3), analyzer=SimpleAnalyzer())
    short = make_item("ああ", seconds=5.0)  # 2 chars: ratio is unstable, not checked
    run(stage, short)
    assert not short.rejected
    off = TextStage(
        TextConfig(max_seconds_per_char=None, min_seconds_per_char=None),
        analyzer=SimpleAnalyzer(),
    )
    slow = make_item("あいうえお", seconds=10.0)
    run(off, slow)
    assert not slow.rejected


def test_stage_length_unit_reading_counts_kana() -> None:
    # 10 surface chars, reading きょうはいいてんきですね = 12 kana.
    cfg = TextConfig(length_unit="reading", max_seconds_per_char=0.40)
    stage = TextStage(cfg, analyzer=fake_hojo_analyzer())
    item = make_item(KYOU["text"], seconds=2.0)
    run(stage, item)
    assert item.metrics["text.num_chars"] == len("きょうはいいてんきですね")
    assert not item.rejected


def test_stage_disabled_does_nothing() -> None:
    stage = TextStage(TextConfig(enabled=False), analyzer=SimpleAnalyzer())
    item = make_item("")
    run(stage, item)
    assert item.decisions == []


def test_stage_accepts_mapping_config() -> None:
    stage = TextStage({"analyzer": "simple"})
    item = make_item("はい", seconds=0.5)
    run(stage, item)
    assert item.metrics["text.analyzer"] == "simple"


@pytest.mark.slow
def test_real_hojo_text_frontend() -> None:
    pymecari = pytest.importorskip("pymecari")
    if not pymecari.models.is_cached("prons_pitch"):
        pytest.skip("Mecari model prons_pitch is not cached")
    stage = TextStage(TextConfig(analyzer="hojo_text"))
    item = make_item(KYOU["text"], seconds=2.0)
    run(stage, item)
    assert not item.rejected
    assert item.text_analysis is not None
    assert item.reading is not None and item.reading.startswith("きょ")
