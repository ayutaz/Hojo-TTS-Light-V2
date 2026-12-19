"""分割合成（hojo_jp.eval.chunking）と、adapter のオプション（CPU のみ、モデルなし）。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.eval.adapters.hojo_onnx import HojoOnnxSynthesizer
from hojo_jp.eval.adapters.hojo_torch import HojoTorchSynthesizer
from hojo_jp.eval.chunking import (
    ChunkConfig,
    TextChunk,
    chunk_seed,
    concat_with_gaps,
    count_chars,
    detect_format,
    make_chunk_config,
    merge_chunk_infos,
    split_sentences,
    split_text,
    synthesize_in_chunks,
)
from hojo_jp.eval.synth import collect_audio

ROOT = Path(__file__).resolve().parents[2]
EVAL_SET = ROOT / "data" / "eval" / "hojo_ja_cat_v1_D.json"

LONG_D = (
    "ユキノ/フ'ル/ヨ'ルニ|ダ'ンロノ/マ'エデ/モ'ーフニ/クルマリナ'ガラ/アタタカ'イ/ス'ープオ/"
    "ノ'ンデイルト|ソ'トノ/ツベ'タサガウ/ソノヨ'ーニ/カンジラレテ|コノママ/ア'サマデ/"
    "シ'ズカニ/スゴ'シテ/イタ'イト/オモ'ッタ。"
)
LONG_RAW = (
    "雪の降る夜に、暖炉の前で毛布にくるまりながら温かいスープを飲んでいると、"
    "外の冷たさがうそのように感じられて、このまま朝まで静かに過ごしていたいと思った。"
)


# -- counting and format ---------------------------------------------------------------------


def test_count_chars_ignores_d_symbols_and_punctuation() -> None:
    assert count_chars("キョ'ーワ/イ'ー/テ'ンキデスネ。") == len("キョーワイーテンキデスネ")
    assert count_chars("ア|イ#/ウ?") == 3
    assert count_chars("今日は、いい天気。") == 7
    assert count_chars("「ＡＢＣ」 12 円") == 6


def test_detect_format() -> None:
    assert detect_format("マ'ドオ/アケル'ト") == "D"
    assert detect_format("ア|イ") == "D"
    assert detect_format("窓を開けると、風が入った。") == "raw"


def test_split_sentences() -> None:
    assert split_sentences("ア'メ。ハレ?クモ!") == ["ア'メ。", "ハレ?", "クモ!"]
    assert split_sentences("円周率は3.14です。次へ。") == ["円周率は3.14です。", "次へ。"]
    assert split_sentences("彼は「行く。」と言った。終わり") == [
        "彼は「行く。」と言った。",
        "終わり",
    ]
    assert split_sentences("本当？！ はい。") == ["本当？！", "はい。"]


# -- split_text --------------------------------------------------------------------------------


def test_short_text_is_returned_unchanged() -> None:
    text = "マ'ドオ/アケル'ト|ツメタイ'/カゼガ/ヘヤ'ニ/ハ'イッテキタ。"
    assert split_text(text, 40) == [TextChunk(text, "end", count_chars(text))]
    # 2 文でも全体が上限以下なら分けない
    two = "ア'メ。ハレ。"
    assert [c.text for c in split_text(two, 40)] == [two]


def test_long_d_splits_at_pauses_without_a_final_mark() -> None:
    chunks = split_text(LONG_D, 30)
    assert [c.text for c in chunks] == [
        "ユキノ/フ'ル/ヨ'ルニ",
        "ダ'ンロノ/マ'エデ/モ'ーフニ/クルマリナ'ガラ/アタタカ'イ/ス'ープオ/ノ'ンデイルト",
        "ソ'トノ/ツベ'タサガウ/ソノヨ'ーニ/カンジラレテ",
        "コノママ/ア'サマデ/シ'ズカニ/スゴ'シテ/イタ'イト/オモ'ッタ。",
    ]
    assert [c.boundary for c in chunks] == ["clause", "clause", "clause", "end"]
    # 2 つ目は句 1 つで上限を超えるが、アクセント句の途中では切らない
    assert chunks[1].n_chars > 30
    assert all("|" not in c.text for c in chunks)


def test_greedy_packing_respects_the_limit() -> None:
    chunks = split_text(LONG_D, 45)
    assert [c.text for c in chunks] == [
        "ユキノ/フ'ル/ヨ'ルニ|ダ'ンロノ/マ'エデ/モ'ーフニ/クルマリナ'ガラ/アタタカ'イ/ス'ープオ/ノ'ンデイルト",
        "ソ'トノ/ツベ'タサガウ/ソノヨ'ーニ/カンジラレテ|コノママ/ア'サマデ/シ'ズカニ/スゴ'シテ/イタ'イト/オモ'ッタ。",
    ]
    assert all(c.n_chars <= 45 for c in chunks)
    # 詰めた塊の内側の | は残る。つなぐと元の文字列（切れ目の | を除く）に戻る
    assert "|".join(c.text for c in chunks) == LONG_D


@pytest.mark.parametrize(
    ("clause_end", "first"),
    [
        ("none", "ユキノ/フ'ル/ヨ'ルニ"),
        ("period", "ユキノ/フ'ル/ヨ'ルニ。"),
        ("keep", "ユキノ/フ'ル/ヨ'ルニ|"),
    ],
)
def test_clause_end_options_d(clause_end: str, first: str) -> None:
    chunks = split_text(LONG_D, 30, clause_end=clause_end)
    assert chunks[0].text == first
    assert chunks[-1].text.endswith("オモ'ッタ。")  # 文末の塊はそのまま


def test_raw_text_splits_at_touten() -> None:
    chunks = split_text(LONG_RAW, 30)
    assert [c.text for c in chunks] == [
        "雪の降る夜に",
        "暖炉の前で毛布にくるまりながら温かいスープを飲んでいると",
        "外の冷たさがうそのように感じられて",
        "このまま朝まで静かに過ごしていたいと思った。",
    ]
    kept = split_text(LONG_RAW, 30, clause_end="keep")
    assert kept[0].text == "雪の降る夜に、"
    assert split_text(LONG_RAW, 30, clause_end="period")[0].text == "雪の降る夜に。"


def test_sentences_are_split_first_and_packed() -> None:
    text = "ア'メガ/フ'ル。" + LONG_D + "ハレ'ル。オワリ。"
    chunks = split_text(text, 30)
    assert chunks[0].text == "ア'メガ/フ'ル。"
    assert chunks[0].boundary == "sentence"
    assert chunks[4].text.endswith("オモ'ッタ。") and chunks[4].boundary == "sentence"
    assert chunks[-1].text == "ハレ'ル。オワリ。"  # 収まる文どうしは詰める
    assert chunks[-1].boundary == "end"


def test_text_without_any_split_point_stays_whole() -> None:
    text = "ア" * 50
    assert [c.text for c in split_text(text, 10)] == [text]


def test_split_text_validates_options() -> None:
    with pytest.raises(ValueError):
        split_text("ア", 10, clause_end="comma")
    with pytest.raises(ValueError):
        split_text("ア", 10, text_format="kana")
    with pytest.raises(ValueError):
        split_text("ア", 0)


def test_eval_set_long_items_are_split_and_others_are_not() -> None:
    items = json.loads(EVAL_SET.read_text(encoding="utf-8"))["items"]
    for it in items:
        for field in ("synth_text", "text"):
            chunks = split_text(it[field], 40)
            if it["category"] == "long":
                assert len(chunks) >= 2, it["id"]
                assert chunks[-1].text.endswith(it[field][-1])
            else:
                assert [c.text for c in chunks] == [it[field]], it["id"]


# -- synthesis helpers -------------------------------------------------------------------------


def test_chunk_seed() -> None:
    assert chunk_seed(42, 0) == 42
    assert chunk_seed(None, 3) is None
    seeds = {chunk_seed(42, k) for k in range(5)}
    assert len(seeds) == 5 and 43 not in seeds  # 隣の文の seed（42+1）と重ならない
    assert chunk_seed(42, 2) == chunk_seed(42, 2)


def test_concat_with_gaps() -> None:
    chunks = [TextChunk("a", "clause", 1), TextChunk("b", "sentence", 1), TextChunk("c", "end", 1)]
    wavs = [np.ones(10, np.float32), np.ones(20, np.float32), np.ones(5, np.float32)]
    out = concat_with_gaps(wavs, chunks, 100, sentence_gap_s=0.5, clause_gap_s=0.1)
    assert out.dtype == np.float32
    assert out.size == 10 + 10 + 20 + 50 + 5
    assert np.all(out[10:20] == 0) and np.all(out[40:90] == 0)


def test_merge_chunk_infos_stop_reason() -> None:
    chunks = [TextChunk("a", "clause", 1), TextChunk("b", "end", 1)]
    ok = [
        {"frames": 3, "stop_reason": "stop_at_3_p0.9"},
        {"frames": 5, "stop_reason": "stop_at_5_p0.8"},
    ]
    merged = merge_chunk_infos(chunks, ok, seeds=[1, 2], durations_s=[0.1, 0.2])
    assert merged["stop_reason"] == "stop_at_5_p0.8"
    assert merged["frames"] == 8 and merged["n_chunks"] == 2 and merged["chunk_stop_fail"] == 0
    assert merged["chunks"][0]["text"] == "a" and merged["chunks"][1]["seed"] == 2
    bad = [ok[0], {"frames": 9, "stop_reason": "text_budget_9_max_stop_p0.000"}]
    merged = merge_chunk_infos(chunks, bad, seeds=[1, 2], durations_s=[0.1, 0.2])
    assert merged["stop_reason"].startswith("text_budget") and merged["chunk_stop_fail"] == 1


def test_synthesize_in_chunks_calls_per_chunk() -> None:
    calls: list[tuple[str, int | None]] = []

    def one(text: str, seed: int | None) -> tuple[np.ndarray, int, dict[str, Any]]:
        calls.append((text, seed))
        return np.full(count_chars(text), 0.5, np.float32), 10, {"stop_reason": "stop_at_1_p1"}

    cfg = ChunkConfig(max_chars=30, sentence_gap_s=1.0, clause_gap_s=0.2)
    wav, sr, info = synthesize_in_chunks(one, LONG_D, 7, cfg)
    assert sr == 10 and len(calls) == 4
    assert [s for _, s in calls] == [chunk_seed(7, k) for k in range(4)]
    n = sum(count_chars(t) for t, _ in calls)
    assert wav.size == n + 3 * 2  # 句の切れ目 3 つ × 0.2 秒 × 10 Hz
    assert info["n_chunks"] == 4 and info["stop_reason"] == "stop_at_1_p1"


def test_chunk_config_validation() -> None:
    assert make_chunk_config(None) is None
    assert make_chunk_config(0) is None
    assert make_chunk_config(40) == ChunkConfig(max_chars=40)
    with pytest.raises(ValueError):
        ChunkConfig(max_chars=40, clause_end="comma")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ChunkConfig(max_chars=40, sentence_gap_s=-1)
    assert ChunkConfig(max_chars=40).describe()["chunk_max_chars"] == 40


# -- adapters ----------------------------------------------------------------------------------


class _Model:
    wav_encoder = type("Enc", (), {"sample_rate": 100})()


def _torch_synth(chunking: ChunkConfig | None, backend: str) -> HojoTorchSynthesizer:
    return HojoTorchSynthesizer(
        model=_Model(),
        model_dir=Path("/nonexistent"),
        device="cpu",
        backend=backend,
        diffusion_steps=1,
        reference_audio=None,
        seed=42,
        generation={"stop_threshold": 0.3},
        checkpoint=None,
        chunking=chunking,
    )


def _fake_backends(synth: Any, calls: list[tuple[str, str, int | None]]) -> None:
    """``_offline`` は配列、``_stream`` はチャンクの列を返す偽物（metrics も埋める）。"""

    def offline(text: str, ref: str, seed: int | None) -> np.ndarray:
        calls.append(("offline", text, seed))
        synth.last_metrics = {"frames": len(text), "stop_reason": f"stop_at_{len(text)}_p0.9"}
        return np.full(len(text), 0.1, np.float32)

    def stream(text: str, ref: str, seed: int | None) -> Iterator[np.ndarray]:
        calls.append(("stream", text, seed))
        metrics = synth.last_metrics
        for ch in text:
            yield np.full(2, 0.1 if ch != "!" else 0.2, np.float32)
        metrics["stop_reason"] = "stop_at_1_p0.9"

    synth._offline = offline
    synth._stream = stream


@pytest.fixture
def ref(tmp_path: Path) -> str:
    path = tmp_path / "ref.wav"
    path.write_bytes(b"RIFF")
    return str(path)


@pytest.mark.parametrize("backend", ["offline", "stream"])
def test_torch_adapter_without_chunking_is_unchanged(backend: str, ref: str) -> None:
    synth = _torch_synth(None, backend)
    calls: list[tuple[str, str, int | None]] = []
    _fake_backends(synth, calls)
    out = synth(LONG_D, reference_audio=ref, seed=3)
    if backend == "offline":
        assert isinstance(out, np.ndarray)
    else:
        assert not isinstance(out, np.ndarray)  # ストリームのまま
    wav = collect_audio(out)
    assert calls == [(backend, LONG_D, 3)]  # 1 回だけ、文全体を、そのままの seed で
    assert wav.size == (len(LONG_D) if backend == "offline" else 2 * len(LONG_D))
    assert "n_chunks" not in synth.last_metrics
    assert "chunk_max_chars" not in synth.info


@pytest.mark.parametrize("backend", ["offline", "stream"])
def test_torch_adapter_chunked(backend: str, ref: str) -> None:
    synth = _torch_synth(ChunkConfig(max_chars=30, sentence_gap_s=0.0, clause_gap_s=0.1), backend)
    calls: list[tuple[str, str, int | None]] = []
    _fake_backends(synth, calls)
    out = synth(LONG_D, reference_audio=ref, seed=3)
    assert isinstance(out, np.ndarray)
    texts = [t for _, t, _ in calls]
    assert texts == [c.text for c in split_text(LONG_D, 30)]
    assert [s for _, _, s in calls] == [chunk_seed(3, k) for k in range(4)]
    per = sum(len(t) for t in texts) * (1 if backend == "offline" else 2)
    assert out.size == per + 3 * 10  # 句の切れ目 3 つ × 0.1 秒 × 100 Hz
    m = synth.last_metrics
    assert m["n_chunks"] == 4 and m["stop_reason"].startswith("stop_at")
    assert len(m["chunks"]) == 4 and m["chunks"][0]["text"] == texts[0]
    assert synth.info["chunk_max_chars"] == 30
    # 短い文は 1 回の呼び出し（入力も seed も分割なしと同じ）
    calls.clear()
    synth("ア'メ。", reference_audio=ref, seed=3)
    assert [(t, s) for _, t, s in calls] == [("ア'メ。", 3)]


def test_onnx_adapter_chunking_option(ref: str) -> None:
    def make(chunking: ChunkConfig | None) -> HojoOnnxSynthesizer:
        return HojoOnnxSynthesizer(
            model=_Model(),
            engine=None,
            model_dir=Path("/nonexistent"),
            reference_audio=None,
            seed=42,
            qwen_decode="static",
            generation={},
            backends={"dit": True},
            chunking=chunking,
        )

    plain = make(None)
    calls: list[tuple[str, str, int | None]] = []
    _fake_backends(plain, calls)
    out = plain(LONG_RAW, reference_audio=ref)
    assert not isinstance(out, np.ndarray)
    assert collect_audio(out).size == 2 * len(LONG_RAW) and calls == [("stream", LONG_RAW, 42)]
    assert "chunk_max_chars" not in plain.info

    chunked = make(ChunkConfig(max_chars=30))
    calls = []
    _fake_backends(chunked, calls)
    wav = chunked(LONG_RAW, reference_audio=ref)
    assert isinstance(wav, np.ndarray)
    assert [t for _, t, _ in calls] == [c.text for c in split_text(LONG_RAW, 30)]
    assert chunked.last_metrics["n_chunks"] == 4


def test_factories_reject_bad_chunk_options(tmp_path: Path) -> None:
    from hojo_jp.eval.adapters import hojo_onnx, hojo_torch

    with pytest.raises(ValueError):
        hojo_torch.create(model_dir=str(tmp_path), chunk_max_chars=40, chunk_clause_end="x")
    with pytest.raises(ValueError):
        hojo_onnx.create(model_dir=str(tmp_path), chunk_max_chars=40, chunk_text_format="x")


def test_period_clause_end_follows_the_script() -> None:
    en = split_text(
        "Please remember to bring your umbrella, because it might rain this afternoon.",
        40,
        clause_end="period",
    )
    assert [c.text for c in en] == [
        "Please remember to bring your umbrella.",
        "because it might rain this afternoon.",
    ]
    zh = split_text("今天天气很好，我们一起去公园散步吧。", 10, clause_end="period")
    assert [c.text for c in zh] == ["今天天气很好。", "我们一起去公园散步吧。"]


def test_split_words_breaks_long_english_clauses_at_natural_points() -> None:
    def texts(t: str, n: int) -> list[str]:
        return [c.text for c in split_text(t, n, clause_end="period", split_words=True)]

    assert texts("We walked along the beach until the sun disappeared behind the hills.", 40) == [
        "We walked along the beach.",
        "until the sun disappeared behind the hills.",
    ]
    assert (
        texts("The children laughed as the little dog chased its tail around the garden.", 40)[0]
        == "The children laughed."
    )
    # 既定（split_words=False）は句の切れ目でしか分けない
    long = "We walked along the beach until the sun disappeared behind the hills."
    assert [c.text for c in split_text(long, 40)] == [long]
    # D 案（空白が無い）は単語で分けない
    d = "マ'ドオ/アケル'ト|ツメタイ'/カゼガ/ヘヤ'ニ/ハ'イッテキタ。"
    assert [c.text for c in split_text(d, 8, split_words=True)] == [
        "マ'ドオ/アケル'ト",
        "ツメタイ'/カゼガ/ヘヤ'ニ/ハ'イッテキタ。",
    ]


def test_auto_chunk_config_picks_settings_by_language() -> None:
    from hojo_jp.eval.chunking import AutoChunkConfig, guess_language, make_chunk_config

    auto = make_chunk_config("auto")
    assert isinstance(auto, AutoChunkConfig)
    assert auto.describe()["chunk_max_chars"] == "auto"
    assert guess_language("マ'ドオ/アケル'ト|ツメタイ'/カゼガ。") == "ja"
    assert guess_language("窓を開けると、冷たい風が入ってきた。") == "ja"
    assert guess_language("今天天气很好，我们一起去公园散步吧。") == "zh"
    assert guess_language("We walked along the beach.") == "en"
    zh = auto.resolve("今天天气很好，我们一起去公园散步吧。")
    assert (zh.max_chars, zh.clause_end, zh.split_words) == (10, "period", False)
    en = auto.resolve("We walked along the beach.")
    assert (en.max_chars, en.clause_end, en.split_words) == (30, "none", True)
    assert auto.resolve("マ'ドオ。").max_chars == 40
    assert make_chunk_config(None) is None and make_chunk_config(0) is None


def test_japanese_auto_puts_each_sentence_in_its_own_chunk() -> None:
    """短い 2 文を 1 つの塊にすると止まりにくい（2026-12-19、NJ4）。日本語の auto は文ごとに分ける。"""
    from hojo_jp.eval.chunking import make_chunk_config, split_text

    d = "キョ'ーワ/トテモイ'ー/テ'ンキデスネ。スコ'シ/サンポニ/デカケマショ'ーカ。"
    cfg = make_chunk_config("auto").resolve(d)
    assert cfg.sentence_per_chunk and cfg.describe()["chunk_sentence_per_chunk"] is True
    chunks = split_text(d, cfg.max_chars, sentence_per_chunk=True)
    assert [c.text for c in chunks] == [
        "キョ'ーワ/トテモイ'ー/テ'ンキデスネ。",
        "スコ'シ/サンポニ/デカケマショ'ーカ。",
    ]
    assert [c.boundary for c in chunks] == ["sentence", "end"]
    # 1 文だけならそのまま。既定（詰める）は今までどおり
    assert [c.text for c in split_text("ヤッタ。", 40, sentence_per_chunk=True)] == ["ヤッタ。"]
    assert len(split_text(d, 40)) == 1
    en = make_chunk_config("auto").resolve("We walked. It rained.")
    assert not en.sentence_per_chunk
