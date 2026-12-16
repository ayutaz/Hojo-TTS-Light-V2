"""English / Mandarin retention check (EXP-022) with a dummy synthesizer and mock ASR."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.eval import multilingual as ml
from hojo_jp.eval.asr.base import MockASR
from hojo_jp.eval.manifest import EvalItem, EvalSet
from hojo_jp.eval.sets.en_zh import EN_SENTENCES, ZH_SENTENCES, en_zh_eval_set

SR = 24000


class SineSynth:
    """Sine tone, 0.05 s per character; raises for texts containing ``fail_on``."""

    sample_rate = SR

    def __init__(self, fail_on: str | None = None, streaming: bool = False) -> None:
        self.fail_on = fail_on
        self.streaming = streaming
        self.last_metrics: dict[str, Any] = {}
        self.calls: list[tuple[str, str | None, int | None]] = []

    def __call__(
        self,
        text: str,
        *,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        seed: int | None = None,
    ) -> Any:
        self.calls.append((text, reference_audio, seed))
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("boom")
        n = int(len(text) * 0.05 * SR)
        wav = (0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / SR)).astype(np.float32)
        self.last_metrics = {"stop_reason": "stop_at_eos", "frames": n // 1920}
        if self.streaming:
            return iter([wav[: n // 2], wav[n // 2 :]])
        return wav


# -- normalization ----------------------------------------------------------------------


def test_normalize_en_punctuation_case_and_spaces() -> None:
    assert ml.normalize_en("  Hello,   World!  ") == "hello world"
    assert ml.normalize_en("Please, remember: it's “fine”.") == "please remember it's fine"
    # curly apostrophe inside a word is kept as ', quotes at word edges are removed
    assert ml.normalize_en("This year’s 'harvest'") == "this year's harvest"
    assert ml.normalize_en("e-mail") == "email"


def test_normalize_zh_punctuation_and_spaces() -> None:
    text, _ = ml.normalize_zh("今天 天气，很好！ 我们（一起）去吧。?")
    assert text == "今天天气很好我们一起去吧"
    half, _ = ml.normalize_zh("你好, 世界.")
    assert half == "你好世界"


def test_normalize_zh_without_zhconv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "zhconv", None)  # import -> ImportError
    text, converted = ml.normalize_zh("這是測試。")
    assert (text, converted) == ("這是測試", False)
    assert ml.score("zh", "这是测试", "這是測試")["t2s"] is False


def test_normalize_zh_with_fake_zhconv(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeZhconv:
        @staticmethod
        def convert(x: str, locale: str) -> str:
            assert locale == "zh-cn"
            return x.replace("這", "这").replace("測", "测").replace("試", "试")

    monkeypatch.setitem(sys.modules, "zhconv", FakeZhconv)
    assert ml.normalize_zh("這是測試。") == ("这是测试", True)
    assert ml.normalize_zh("這是測試。", t2s=False) == ("這是測試", False)
    s = ml.score("zh", "这是测试", "這是測試")
    assert s["err"] == 0.0 and s["t2s"] is True


# -- edit distance / scores -------------------------------------------------------------


def test_word_and_char_errors() -> None:
    assert ml.word_errors("a b c", "a b c") == 0
    assert ml.word_errors("a b c", "a x c") == 1  # substitution
    assert ml.word_errors("a b c", "a b c d") == 1  # insertion
    assert ml.word_errors("a b c", "a c") == 1  # deletion
    assert ml.word_errors(["the", "cat"], ["a", "cat", "sat"]) == 2
    assert ml.char_errors("今天很好", "今天不好") == 1
    assert ml.char_errors("今天很好", "今天很好吧") == 1
    assert ml.char_errors("今天很好", "今很好") == 1
    assert ml.levenshtein("kitten", "sitting") == 3


def test_score_en_wer() -> None:
    s = ml.score("en", "The cat sat on the mat.", "the cat sat on a mat")
    assert s["metric"] == "wer"
    assert s["errors"] == 1 and s["ref_len"] == 6
    assert s["err"] == pytest.approx(1 / 6)
    assert s["ref_norm"] == "the cat sat on the mat"
    assert s["t2s"] is False
    # insertion + deletion
    s2 = ml.score("en", "a b c d", "a c d e f")
    assert s2["errors"] == 3 and s2["err"] == pytest.approx(0.75)


def test_score_zh_cer() -> None:
    s = ml.score("zh", "今天天气很好。", "今天天气不好")
    assert s["metric"] == "cer"
    assert (s["errors"], s["ref_len"]) == (1, 6)
    assert s["hyp_norm"] == "今天天气不好"


def test_score_errors() -> None:
    with pytest.raises(ValueError):
        ml.score("en", "...", "hello")
    with pytest.raises(ValueError):
        ml.score("ja", "こんにちは", "こんにちは")


# -- eval set ---------------------------------------------------------------------------


def test_sentence_sets() -> None:
    assert len(EN_SENTENCES) >= 30 and len(ZH_SENTENCES) >= 30
    assert len(set(EN_SENTENCES)) == len(EN_SENTENCES)
    assert len(set(ZH_SENTENCES)) == len(ZH_SENTENCES)
    for s in (*EN_SENTENCES, *ZH_SENTENCES):
        assert not re.search(r"[0-9０-９%$&@#/+=]", s), s
    for s in EN_SENTENCES:
        assert 8 <= len(s.split()) <= 25, s
        assert "-" not in s, s
    for s in ZH_SENTENCES:
        n = len(ml.normalize_zh(s, t2s=False)[0])
        assert 10 <= n <= 35, s
        assert not re.search(r"[A-Za-z]", s), s
    # EXP-001 continuity (smoke sentences without numbers)
    assert "今天天气很好，我们一起去公园散步吧。" in ZH_SENTENCES
    assert any(s.startswith("Lions hunt") for s in EN_SENTENCES)


def test_en_zh_eval_set() -> None:
    es = en_zh_eval_set()
    assert (es.name, es.version) == ("hojo_en_zh_v1", "1")
    assert len(es.items) == len(EN_SENTENCES) + len(ZH_SENTENCES)
    first = es.items[0]
    assert first.id == "en-001" and first.subset == "en" and first.meta == {"lang": "en"}
    assert first.category == "normal" and first.source == "handwritten"
    zh = [it for it in es.items if it.subset == "zh"]
    assert zh[0].id == "zh-001" and zh[-1].id == f"zh-{len(ZH_SENTENCES):03d}"

    small = en_zh_eval_set(langs=("zh",), limit_per_lang=3)
    assert [it.id for it in small.items] == ["zh-001", "zh-002", "zh-003"]
    assert small.content_sha256() != es.content_sha256()
    assert es.content_sha256() == en_zh_eval_set().content_sha256()
    with pytest.raises(ValueError):
        en_zh_eval_set(langs=("ja",))


# -- runner -----------------------------------------------------------------------------


def _toy_set() -> EvalSet:
    items = (
        EvalItem(id="en-001", text="The cat sat on the mat.", subset="en", meta={"lang": "en"}),
        EvalItem(id="en-002", text="Good morning everyone.", subset="en", meta={"lang": "en"}),
        EvalItem(id="zh-001", text="今天天气很好。", subset="zh", meta={"lang": "zh"}),
        EvalItem(id="zh-002", text="请把盐递给我。", subset="zh", meta={"lang": "zh"}),
    )
    return EvalSet(name="toy", version="1", items=items)


ASR_EN = MockASR({"en-001": "the cat sat on a mat", "en-002": "Good morning, everyone!"})
ASR_ZH = MockASR({"zh-001": "今天天气不好", "zh-002": "请把盐递给我"})


def test_run_multilingual_outputs(tmp_path: Path) -> None:
    synth = SineSynth(streaming=True)
    out = tmp_path / "run"
    logs: list[str] = []
    result = ml.run_multilingual(
        synth,
        _toy_set(),
        asr={"en": ASR_EN, "zh": ASR_ZH},
        out_dir=out,
        reference_audio="ref.wav",
        system={"name": "base"},
        seed=7,
        log=logs.append,
    )
    assert all(call[1:] == ("ref.wav", 7) for call in synth.calls)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert rows == result["rows"]
    assert [r["id"] for r in rows] == ["en-001", "en-002", "zh-001", "zh-002"]
    keys = {
        "id",
        "lang",
        "text",
        "hypothesis",
        "metric",
        "err",
        "errors",
        "ref_len",
        "duration_s",
        "synth_wall_s",
        "rtf",
        "stop_reason",
        "status",
        "error",
    }
    assert keys <= set(rows[0])
    r0 = rows[0]
    assert r0["metric"] == "wer" and r0["err"] == pytest.approx(1 / 6)
    assert r0["stop_reason"] == "stop_at_eos" and r0["status"] == "ok"
    assert r0["duration_s"] == pytest.approx(int(len(r0["text"]) * 0.05 * SR) / SR)
    assert r0["rtf"] > 0
    assert rows[2]["metric"] == "cer" and rows[2]["err"] == pytest.approx(1 / 6)
    assert (out / "audio" / "zh-002.wav").exists()
    assert len(logs) == 4

    summary = json.loads((out / "summary.json").read_text())
    assert summary == result["summary"]
    assert summary["task"] == "en_zh"
    assert summary["system"] == {"name": "base"}
    assert summary["asr"]["en"]["backend"] == "mock"
    assert summary["reference_audio"] == "ref.wav" and summary["seed"] == 7
    assert summary["eval_set"] == {
        "name": "toy",
        "version": "1",
        "content_sha256": _toy_set().content_sha256(),
        "n": 4,
    }
    en = summary["by_lang"]["en"]
    assert en["metric"] == "wer" and en["n"] == 2 and en["n_failed"] == 0
    assert en["mean"] == pytest.approx(1 / 12)
    assert en["micro"] == pytest.approx(1 / 9)  # 1 error / (6 + 3) words
    assert en["median"] == pytest.approx(1 / 12)
    assert en["n_over_0_5"] == 0
    lo, hi = en["ci95"]
    assert lo <= en["mean"] <= hi
    zh = summary["by_lang"]["zh"]
    assert zh["metric"] == "cer" and zh["n"] == 2
    assert zh["micro"] == pytest.approx(1 / 12)
    assert summary["created_at"].endswith("+00:00")


def test_run_multilingual_synth_error_row(tmp_path: Path) -> None:
    result = ml.run_multilingual(
        SineSynth(fail_on="cat"),
        _toy_set(),
        asr={"en": ASR_EN, "zh": ASR_ZH},
        out_dir=tmp_path,
        reference_audio="ref.wav",
        system={"name": "x"},
        save_audio=False,
        log=lambda _: None,
    )
    bad = result["rows"][0]
    assert bad["status"] == "error" and bad["error"].startswith("synth: RuntimeError")
    assert bad["err"] is None and bad["hypothesis"] is None
    en = result["summary"]["by_lang"]["en"]
    assert (en["n"], en["n_failed"]) == (1, 1)
    assert en["mean"] == pytest.approx(0.0)
    assert not (tmp_path / "audio").exists()


def test_run_multilingual_requires_asr_per_lang(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        ml.run_multilingual(
            SineSynth(),
            _toy_set(),
            asr={"en": ASR_EN},
            out_dir=tmp_path,
            reference_audio="ref.wav",
            system={},
        )


def test_paired_lang_compare() -> None:
    def row(i: str, err: float, text: str = "t", status: str = "ok") -> dict[str, Any]:
        return {"id": i, "lang": "en", "text": text, "err": err, "status": status}

    a = [row("en-001", 0.0), row("en-002", 0.1), row("en-003", 0.2), row("en-004", 0.5)]
    # shuffled order; en-003 failed in b; en-004 has a different text; en-005 only in b
    b = [
        row("en-002", 0.3),
        row("en-001", 0.1),
        row("en-003", 0.0, status="error"),
        row("en-004", 0.0, text="other"),
        row("en-005", 0.0),
        {"id": "zh-001", "lang": "zh", "text": "t", "err": 0.9, "status": "ok"},
    ]
    res = ml.paired_lang_compare(a, b, "en")
    assert res is not None
    assert res["n"] == 2 and res["n_dropped"] == 3
    assert res["difference"] == pytest.approx(0.15)  # mean of (0.1-0.0, 0.3-0.1)
    assert res["worse"] == 2 and res["lang"] == "en" and res["metric"] == "wer"
    assert ml.paired_lang_compare(a[:1], b, "en") is None


# -- CLI --------------------------------------------------------------------------------


def test_parse_synth_opts() -> None:
    opts = ml.parse_synth_opts(
        ["device=cuda", "diffusion_steps=4", "temperature=0.7", "chunk=TRUE", "x=false", "p=a=b"]
    )
    assert opts == {
        "device": "cuda",
        "diffusion_steps": 4,
        "temperature": 0.7,
        "chunk": True,
        "x": False,
        "p": "a=b",
    }
    assert isinstance(opts["diffusion_steps"], int)
    with pytest.raises(ValueError):
        ml.parse_synth_opts(["novalue"])


def test_parse_args_defaults_and_values() -> None:
    args = ml.parse_args(
        ["--reference-audio", "r.wav", "--out", "o", "--system-name", "j1", "--synth-opt", "a=1"]
    )
    assert args.synth == "hojo_torch" and args.langs == ["en", "zh"]
    assert args.asr_model == "whisper-large-v3" and args.asr_device == "cuda"
    assert args.seed == 42 and args.no_save_audio is False and args.limit_per_lang is None
    assert args.synth_opt == ["a=1"] and args.out == Path("o")
    args2 = ml.parse_args(
        [
            *("--reference-audio", "r.wav", "--out", "o", "--system-name", "j1"),
            *("--langs", "zh", "--limit-per-lang", "5", "--no-save-audio", "--seed", "1"),
        ]
    )
    assert args2.langs == ["zh"] and args2.limit_per_lang == 5
    assert args2.no_save_audio is True and args2.seed == 1
    assert ml._asr_config(args, "zh") == {
        "backend": "hf_whisper",
        "model": "whisper-large-v3",
        "language": "zh",
        "device": "cuda",
    }


def test_main_end_to_end_with_dummy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "o"
    rc = ml.main(
        [
            *("--synth", "dummy", "--synth-opt", "seconds_per_char=0.01"),
            *("--synth-opt", "streaming=true", "--asr-backend", "mock"),
            *("--reference-audio", "r.wav", "--out", str(out), "--system-name", "toy"),
            *("--limit-per-lang", "2", "--no-save-audio"),
        ]
    )
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["system"]["options"] == {"seconds_per_char": 0.01, "streaming": True}
    assert summary["eval_set"]["name"] == "hojo_en_zh_v1" and summary["eval_set"]["n"] == 4
    # the mock ASR returns "" -> every word / character is an error
    assert summary["by_lang"]["en"]["mean"] == pytest.approx(1.0)
    assert summary["by_lang"]["zh"]["mean"] == pytest.approx(1.0)
    assert "wrote" in capsys.readouterr().out
