"""English / Chinese replay data (EXP-022): language handling of the text / ASR stages, the
writer, merge and the p4 configs. No network, no model download."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.data import merge as M
from hojo_jp.data.pipeline.asr import ASR_SAMPLE_RATE, DEFAULT_MODEL_ID, AsrConfig, AsrStage
from hojo_jp.data.pipeline.config import load_config
from hojo_jp.data.pipeline.lang import (
    item_language,
    normalize_en_words,
    normalize_language,
    normalize_zh_chars,
    raw_frontend_id,
    upstream_raw_text,
    wer,
)
from hojo_jp.data.pipeline.postprocess import postprocess
from hojo_jp.data.pipeline.text import TextConfig, TextStage
from hojo_jp.data.pipeline.types import Item
from hojo_jp.data.pipeline.writer import DatasetWriter, read_jsonl

REPO = Path(__file__).resolve().parents[3]
SR = 24000


def make_item(
    text: str,
    seconds: float = 2.0,
    *,
    language: str | None = None,
    utt_id: str = "u",
    source: str = "src",
    text_source: str = "asr",
) -> Item:
    meta: dict[str, Any] = {}
    if language is not None:
        meta["language"] = language
    return Item(
        source=source,
        utt_id=utt_id,
        speaker_key=f"{source}/spk",
        text=text,
        text_source=text_source,
        audio=np.zeros(round(seconds * SR), dtype=np.float32),
        sample_rate=SR,
        meta=meta,
        orig_sample_rate=SR,
        orig_num_samples=round(seconds * SR),
    )


class ExplodingAnalyzer:
    """Mecari stand-in that must never be called for en / zh."""

    name = "hojo_text"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def analyze(self, text: str) -> str:
        self.calls.append(text)
        return text

    def to_json(self, analysis: Any) -> dict[str, Any]:
        return {"text": analysis, "tokens": []}

    def reading(self, analysis: Any) -> str:
        return "てすと"


# -- lang helpers --------------------------------------------------------------------------


def test_normalize_language_aliases_and_typos() -> None:
    assert normalize_language("EN") == "en"
    assert normalize_language("en-US") == "en"
    assert normalize_language("zh_CN") == "zh"
    assert normalize_language("cmn") == "zh"
    assert normalize_language("ja") == "ja"
    with pytest.raises(ValueError):
        normalize_language("klingon")


def test_item_language_prefers_config_and_tolerates_unknown_meta() -> None:
    assert item_language({}) == "ja"
    assert item_language({"language": "zh"}) == "zh"
    assert item_language({"language": "zh"}, "en") == "en"
    assert item_language({"language": "??"}) == "ja"  # Phase 2 sources keep working
    with pytest.raises(ValueError):
        item_language({"language": "??"}, strict=True)
    with pytest.raises(ValueError):
        item_language({}, "xx")


def test_upstream_raw_text_only_strips_and_collapses_whitespace() -> None:
    # Upstream inference: str(text).strip(); no NFKC, case and punctuation kept.
    assert upstream_raw_text("  Hello,  World!\n") == "Hello, World!"
    assert upstream_raw_text("你好，世界。 ") == "你好，世界。"  # full-width kept
    assert upstream_raw_text("ＡＢＣ") == "ＡＢＣ"  # no NFKC
    assert raw_frontend_id("en") == "upstream-raw-en-r1"
    assert raw_frontend_id("zh-CN") == "upstream-raw-zh-r1"
    with pytest.raises(ValueError):
        raw_frontend_id("ja")


def test_en_words_and_wer() -> None:
    assert normalize_en_words("It's a TEST, isn't it?") == ["it's", "a", "test", "isn't", "it"]
    assert normalize_en_words("rock 'n' roll") == ["rock", "n", "roll"]
    ref = normalize_en_words("the cat sat on the mat")
    assert wer(ref, normalize_en_words("the cat sat on a mat")) == pytest.approx(1 / 6)
    assert wer([], ["x"]) is None


def test_zh_chars_without_punctuation_and_no_silent_conversion() -> None:
    assert normalize_zh_chars("你好，世界。 Hi!") == "你好世界hi"
    assert normalize_zh_chars("轉戰") == "轉戰"  # traditional stays unless asked


# -- text stage ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("en", "  Hello there, world. ", "Hello there, world."),
        ("zh", "你好，我们开始吧。", "你好，我们开始吧。"),
    ],
)
def test_text_stage_raw_path_never_calls_mecari(language: str, text: str, expected: str) -> None:
    analyzer = ExplodingAnalyzer()
    stage = TextStage({"language": language, "max_seconds_per_char": None}, analyzer=analyzer)
    item = make_item(text, 2.0)
    stage.process([item])
    assert not item.rejected
    assert analyzer.calls == []
    assert item.text_rendered == expected
    assert item.frontend_id == f"upstream-raw-{language}-r1"
    assert item.text_analysis is None and item.reading is None
    assert item.meta["language"] == language
    assert item.metrics["text.analyzer"] == "raw"
    assert item.decisions[-1].detail["frontend_id"] == item.frontend_id


def test_text_stage_language_from_source_meta_and_japanese_unchanged() -> None:
    analyzer = ExplodingAnalyzer()
    stage = TextStage({"max_seconds_per_char": None}, analyzer=analyzer)
    en = make_item("Good morning everyone", 2.0, language="EN", utt_id="e")
    ja = make_item("テスト", 1.0, utt_id="j")
    stage.process([en, ja])
    assert en.text_rendered == "Good morning everyone" and en.meta["language"] == "en"
    assert ja.text_rendered is None and ja.frontend_id is None
    assert ja.reading == "てすと" and ja.meta["language"] == "ja"
    assert analyzer.calls == ["テスト"]


def test_text_stage_length_check_uses_language_thresholds() -> None:
    stage = TextStage(
        {"language": "en", "max_seconds_per_char": 0.25, "min_seconds_per_char": 0.03},
        analyzer=ExplodingAnalyzer(),
    )
    ok = make_item("This is a normal sentence", 1.8, utt_id="ok")  # 20 letters, 0.09 s/char
    slow = make_item("Hi there", 6.0, utt_id="slow")  # 7 letters, 0.86 s/char: text cut
    fast = make_item("x" * 100, 1.0, utt_id="fast")
    stage.process([ok, slow, fast])
    assert not ok.rejected
    assert slow.rejection is not None and slow.rejection.reason == "text_audio_length_mismatch"
    assert slow.rejection.detail["bound"] == "max"
    assert fast.rejection is not None and fast.rejection.detail["bound"] == "min"


def test_text_config_rejects_unknown_language() -> None:
    with pytest.raises(ValueError):
        TextConfig.from_mapping({"language": "fr"})


# -- ASR stage -----------------------------------------------------------------------------


class FakeBackend:
    def __init__(self, by_seconds: dict[float, str]) -> None:
        self.by_seconds = by_seconds

    def transcribe(self, batch: Sequence[np.ndarray]) -> list[str]:
        return [self.by_seconds.get(round(len(a) / ASR_SAMPLE_RATE, 2), "") for a in batch]


def _no_reading(text: str) -> str:
    raise AssertionError("the Japanese reading must not be used for en / zh")


def test_asr_config_refuses_kotoba_for_english() -> None:
    with pytest.raises(ValueError, match="multilingual"):
        AsrConfig.from_mapping({"language": "en"})
    cfg = AsrConfig.from_mapping({"language": "en", "model_id": "openai/whisper-large-v3-turbo"})
    assert cfg.language == "en" and cfg.model_id != DEFAULT_MODEL_ID


def test_asr_english_wer() -> None:
    cfg = {"language": "en", "model_id": "openai/whisper-large-v3-turbo", "max_raw_cer": 0.2}
    backend = FakeBackend({2.0: "hello there, general kenobi", 3.0: "something else entirely"})
    stage = AsrStage(cfg, backend=backend, reading_fn=_no_reading)
    good = make_item("Hello there, General Kenobi!", 2.0, language="en", utt_id="g")
    bad = make_item("Hello there, General Kenobi!", 3.0, language="en", utt_id="b")
    stage.process([good, bad])
    assert not good.rejected
    assert good.metrics["asr.wer"] == 0.0 and good.metrics["asr.cer_basis"] == "wer"
    assert good.metrics["asr.comparison"] == "asr_vs_asr"
    assert bad.rejection is not None and bad.rejection.reason == "asr_mismatch"
    assert bad.rejection.detail["language"] == "en"


def test_asr_chinese_cer_drops_traditional_transcripts() -> None:
    cfg = {"language": "zh", "model_id": "openai/whisper-large-v3-turbo", "max_raw_cer": 0.15}
    backend = FakeBackend({2.0: "我们开始吧", 3.0: "中华民国四十四年底又转战佛山"})
    stage = AsrStage(cfg, backend=backend, reading_fn=_no_reading)
    simp = make_item("我们开始吧。", 2.0, language="zh", utt_id="s")
    trad = make_item("中華民國四十四年底又轉戰佛山。", 3.0, language="zh", utt_id="t")
    stage.process([simp, trad])
    assert not simp.rejected and simp.metrics["asr.cer_raw"] == 0.0
    assert trad.rejection is not None and trad.rejection.reason == "asr_mismatch"


def test_asr_rejects_items_of_another_language() -> None:
    cfg = {"language": "en", "model_id": "openai/whisper-large-v3-turbo"}
    stage = AsrStage(cfg, backend=FakeBackend({}), reading_fn=_no_reading)
    item = make_item("你好", 2.0, language="zh")
    stage.process([item])
    assert item.rejection is not None and item.rejection.reason == "language_mismatch"


def test_asr_japanese_default_unchanged_for_items_without_language() -> None:
    stage = AsrStage({}, backend=FakeBackend({2.0: "てすと"}), reading_fn=lambda t: "てすと")
    item = make_item("テスト", 2.0)
    stage.process([item])
    assert not item.rejected and item.metrics["asr.cer_basis"] == "reading"


# -- writer and merge ----------------------------------------------------------------------


def _finished(item: Item, seed: int) -> Item:
    item.released_num_samples = item.orig_num_samples
    item.audio_sha256 = f"sha-{item.utt_id}"
    item.latent = np.full((25, 64), seed, dtype=np.float32)
    emb = np.zeros(256, dtype=np.float32)
    emb[seed % 256] = 1.0
    item.speaker_embedding = emb
    return item


def _write(root: Path, items: list[Item]) -> Path:
    writer = DatasetWriter(
        root,
        latent_meta={"vae_checkpoint_sha256": "vae", "preprocessing_version": "p4"},
        speaker_meta={"speaker_encoder_sha256": "ecapa", "preprocessing_version": "p4"},
    )
    writer.write_shard(0, items, timings={}, wall_sec=0.1)
    return root


def _en_output(root: Path) -> Path:
    stage = TextStage(
        {"language": "en", "max_seconds_per_char": None}, analyzer=ExplodingAnalyzer()
    )
    items = [
        make_item(f"Sentence number {i}.", 2.0, utt_id=f"e{i}", source="emilia_yodas_en")
        for i in range(3)
    ]
    stage.process(items)
    return _write(root, [_finished(it, i) for i, it in enumerate(items)])


def _ja_output(root: Path) -> Path:
    items = []
    for i in range(2):
        it = make_item(f"台詞{i}", 2.0, utt_id=f"j{i}", source="jsut", text_source="script")
        it.reading = "せりふ"
        it.text_analysis = {"schema": 1, "tokens": []}
        it.meta["language"] = "ja"
        items.append(_finished(it, 10 + i))
    return _write(root, items)


def test_writer_puts_rendered_text_in_manifest_and_text_rows(tmp_path: Path) -> None:
    root = _en_output(tmp_path / "en")
    rows = read_jsonl(root / "manifest" / "shard-00000.jsonl")
    assert {r["language"] for r in rows} == {"en"}
    assert rows[0]["text_rendered"] == "Sentence number 0."
    assert rows[0]["frontend_id"] == "upstream-raw-en-r1"
    assert "reading" not in rows[0]
    text = read_jsonl(root / "text" / "shard-00000.jsonl")
    assert text[0]["text_rendered"] == "Sentence number 0." and "analysis" not in text[0]
    assert text[0]["language"] == "en"


def test_merge_keeps_rendered_rows_and_export_skips_non_japanese(tmp_path: Path) -> None:
    en = _en_output(tmp_path / "en")
    ja = _ja_output(tmp_path / "ja")
    out = tmp_path / "merged"
    manifest = M.merge(out, [M.MergeInput(ja, "jsut"), M.MergeInput(en, "emilia_yodas_en")])
    assert manifest["by_language"]["en"]["utterances"] == 3
    assert manifest["by_language"]["ja"]["utterances"] == 2
    assert manifest["text_rows_with_analysis"] == 5  # 2 analysed (ja) + 3 rendered (en)
    merged_rows = [r for p in sorted((out / "manifest").glob("*.jsonl")) for r in read_jsonl(p)]
    assert sum(1 for r in merged_rows if r.get("text_rendered")) == 3

    n = M.export_text(out, tmp_path / "mecari" / "input.jsonl")
    exported = read_jsonl(tmp_path / "mecari" / "input.jsonl")
    assert n == 2 and {r["source"] for r in exported} == {"jsut"}

    # the round trip writes only the Japanese shards: en text/ files survive
    analysed = tmp_path / "mecari" / "analysed.jsonl"
    analysed.write_text(
        "".join(
            f'{{"utterance_id": "{r["utterance_id"]}", "analysis": {{"tokens": []}}}}\n'
            for r in exported
        ),
        "utf-8",
    )
    result = M.split_text(analysed, tmp_path / "mecari" / "input.jsonl", out / "text")
    assert result["shards"] == 1
    assert (out / "text" / "shard-00001.jsonl").read_text("utf-8").count("text_rendered") == 3

    postprocess(out, {**M.DEFAULT_POSTPROCESS, "ratios": {"train": 1.0, "val": 0.0, "test": 0.0}})
    report = M.check(out)
    assert report["by_language"]["en"]["text_rendered"] == 3
    assert report["by_language"]["en"].get("usable:train", 0) == 3
    assert report["by_language"]["ja"]["analysis"] == 2


# -- configs -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "language"),
    [
        ("p4_emilia_yodas_en", "en"),
        ("p4_libritts_r_en", "en"),
        ("p4_aishell3_zh", "zh"),
        ("p4_emilia_yodas_zh", "zh"),
    ],
)
def test_p4_configs_parse_with_language(name: str, language: str) -> None:
    cfg, _ = load_config(REPO / "configs" / "data" / f"{name}.yaml")
    text = TextConfig.from_mapping(cfg.stage_section("text"))
    asr = AsrConfig.from_mapping(cfg.stage_section("asr"))
    assert text.language == language and asr.language == language
    assert asr.model_id != DEFAULT_MODEL_ID  # never kotoba-whisper for en / zh
    assert cfg.output_dir == f"/workspace/data/p4/{name.removeprefix('p4_')}"
    assert cfg.stage_enabled("features") and cfg.stage_enabled("quality")


def test_remerge_j1_merged_dir_with_replay_keeps_sources_and_analysis(tmp_path: Path) -> None:
    """J2 data: the J1 merged dir (text/ already analysed) + the p4 outputs, no Mecari redo."""
    ja = _ja_output(tmp_path / "ja")
    j1 = tmp_path / "j1_merged"
    M.merge(j1, [M.MergeInput(ja, "jsut")])
    en = _en_output(tmp_path / "en")
    j2 = tmp_path / "j2"
    manifest = M.merge(j2, [M.MergeInput(j1), M.MergeInput(en)])
    assert manifest["by_source"]["jsut"]["utterances"] == 2  # the rows' own source is kept
    assert manifest["by_source"]["emilia_yodas_en"]["utterances"] == 3  # dataset_id
    postprocess(j2, {**M.DEFAULT_POSTPROCESS, "ratios": {"train": 1.0, "val": 0.0, "test": 0.0}})
    report = M.check(j2)
    assert report["by_language"]["ja"]["usable:train"] == 2
    assert report["by_language"]["en"]["usable:train"] == 3
