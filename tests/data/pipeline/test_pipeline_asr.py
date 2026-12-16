"""Tests of the ASR text-agreement stage (hojo_jp.data.pipeline.asr).

A fake backend maps the (16 kHz) length of each clip to a transcript, so no model is
loaded. The test with a real Whisper is ``slow`` and skips when the weights are not cached.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from hojo_jp.data.pipeline.asr import (
    ASR_SAMPLE_RATE,
    BACKENDS,
    AsrBackend,
    AsrConfig,
    AsrStage,
    TransformersWhisperBackend,
    build_backend,
    cer,
    levenshtein,
    normalize_raw,
    normalize_reading,
    register_backend,
    resolve_device,
    resolve_dtype,
)
from hojo_jp.data.pipeline.text import simple_reading
from hojo_jp.data.pipeline.types import Item

SR = 24_000


def make_item(
    text: str, seconds: float, text_source: str = "script", utt_id: str | None = None
) -> Item:
    return Item(
        source="test",
        utt_id=utt_id or f"{text}-{seconds}",
        speaker_key="spk",
        text=text,
        text_source=text_source,
        audio=np.zeros(round(seconds * SR), dtype=np.float32),
        sample_rate=SR,
    )


class FakeBackend:
    """Transcript chosen by the duration (seconds, 2 decimals) of the 16 kHz input."""

    def __init__(self, by_seconds: dict[float, str], fail_on: set[float] | None = None) -> None:
        self.by_seconds = by_seconds
        self.fail_on = fail_on or set()
        self.batches: list[list[int]] = []

    def transcribe(self, batch: Sequence[np.ndarray]) -> list[str]:
        self.batches.append([len(a) for a in batch])
        out = []
        for a in batch:
            assert a.dtype == np.float32 and a.ndim == 1
            sec = round(len(a) / ASR_SAMPLE_RATE, 2)
            if sec in self.fail_on:
                raise RuntimeError(f"cannot decode {sec}")
            out.append(self.by_seconds.get(sec, ""))
        return out


# -- CER -----------------------------------------------------------------------------


def test_levenshtein() -> None:
    assert levenshtein("", "") == 0
    assert levenshtein("abc", "") == 3
    assert levenshtein("", "ab") == 2
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("きょうは", "きょうわ") == 1


def test_cer() -> None:
    assert cer("あいう", "あいう") == 0.0
    assert cer("あいうえ", "あいえ") == pytest.approx(0.25)
    assert cer("あい", "あいうえお") == pytest.approx(1.5)  # insertions can exceed 1
    assert cer("", "あ") is None


def test_normalize_raw_matches_cutetts() -> None:
    # CuteTTS-jp evaluate_japanese_cer.normalize: NFKC + remove punctuation, spaces and ー.
    assert normalize_raw("本当に？　すごい！信じられない…。") == "本当にすごい信じられない"
    assert normalize_raw("ラーメン、ください") == "ラメンください"
    assert normalize_raw("ＡＢＣ１２３") == "ABC123"
    # Beyond CuteTTS-jp: every Unicode symbol (♪ ☆ 【】) is removed as well.
    assert normalize_raw("やった♪【完】") == "やった完"


def test_normalize_reading() -> None:
    assert normalize_reading("キョーワ、イイテンキ。") == "きょわいいてんき"
    assert normalize_reading("きょうは") == "きょうは"


# -- config / registry ---------------------------------------------------------------


def test_config_defaults_and_from_mapping() -> None:
    c = AsrConfig()
    assert c.enabled is True
    assert c.backend == "transformers_whisper"
    assert c.model_id == "kotoba-tech/kotoba-whisper-v2.0"
    assert c.max_cer == pytest.approx(0.2)
    assert c.max_seconds == pytest.approx(30.0)
    c2 = AsrConfig.from_mapping({"model_id": "openai/whisper-tiny", "max_cer": 0.3})
    assert c2.model_id == "openai/whisper-tiny" and c2.max_cer == pytest.approx(0.3)
    with pytest.raises(ValueError, match="unknown"):
        AsrConfig.from_mapping({"max_ce": 0.3})
    with pytest.raises(ValueError):
        AsrConfig.from_mapping({"without_reading": "maybe"})
    with pytest.raises(ValueError):
        AsrConfig.from_mapping({"batch_size": 0})


def test_registry() -> None:
    assert "transformers_whisper" in BACKENDS
    with pytest.raises(ValueError, match="unknown ASR backend"):
        build_backend(AsrConfig(backend="nope"))

    made: list[AsrConfig] = []

    def factory(cfg: AsrConfig) -> AsrBackend:
        made.append(cfg)
        return FakeBackend({})

    register_backend("fake_for_test", factory)
    try:
        cfg = AsrConfig(backend="fake_for_test")
        backend = build_backend(cfg)
        assert isinstance(backend, FakeBackend)
        assert made == [cfg]
        # The stage builds its backend lazily from the config.
        stage = AsrStage(cfg, reading_fn=simple_reading)
        item = make_item("あ", 1.0)
        stage.process([item])
        assert len(made) == 2
    finally:
        BACKENDS.pop("fake_for_test", None)


def test_resolve_device_and_dtype() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in ("cpu", "cuda")
    import torch

    assert resolve_dtype("auto", "cuda") == torch.float16
    assert resolve_dtype("auto", "cpu") == torch.float32
    assert resolve_dtype("bfloat16", "cuda") == torch.bfloat16
    with pytest.raises(ValueError):
        resolve_dtype("int8", "cpu")


# -- stage ---------------------------------------------------------------------------


def stage_with(
    backend: AsrBackend,
    reading_fn: Callable[[str], str | None] | None = simple_reading,
    **cfg: object,
) -> AsrStage:
    return AsrStage(AsrConfig.from_mapping(cfg), backend=backend, reading_fn=reading_fn)


def test_match_is_accepted_and_metrics_are_set() -> None:
    backend = FakeBackend({1.0: "こんにちは。"})
    stage = stage_with(backend)
    assert stage.name == "asr"
    item = make_item("こんにちは！", 1.0)
    stage.process([item])
    assert not item.rejected
    assert item.asr_text == "こんにちは。"
    m = item.metrics
    assert m["asr.cer_reading"] == 0.0
    assert m["asr.cer_raw"] == 0.0
    assert m["asr.cer"] == 0.0
    assert m["asr.cer_basis"] == "reading"
    assert m["asr.ref_len_reading"] == 5
    assert m["asr.text_source"] == "script"
    d = item.decisions[-1]
    assert d.ok and d.stage == "asr"
    assert d.detail["comparison"] == "text_vs_asr"
    assert d.detail["text_source"] == "script"


def test_reading_cer_forgives_spelling_differences() -> None:
    # ASR writes katakana for the same sound: raw CER is high, reading CER is 0.
    backend = FakeBackend({1.0: "コンニチハ"})
    item = make_item("こんにちは", 1.0)
    stage_with(backend).process([item])
    assert item.metrics["asr.cer_raw"] == pytest.approx(1.0)
    assert item.metrics["asr.cer_reading"] == 0.0
    assert not item.rejected


def test_mismatch_is_rejected() -> None:
    backend = FakeBackend({1.0: "さようなら"})
    item = make_item("こんにちは", 1.0)
    stage_with(backend).process([item])
    rej = item.rejection
    assert rej is not None and rej.stage == "asr" and rej.reason == "asr_mismatch"
    assert rej.detail["cer"] > 0.2
    assert rej.detail["basis"] == "reading"
    assert rej.detail["asr_text"] == "さようなら"


def test_threshold_is_configurable() -> None:
    backend = FakeBackend({1.0: "あいうえか"})  # 1 / 5 = 0.2
    ok = make_item("あいうえお", 1.0)
    stage_with(backend, max_cer=0.2).process([ok])
    assert not ok.rejected
    ng = make_item("あいうえお", 1.0)
    stage_with(backend, max_cer=0.1).process([ng])
    assert ng.rejected


def test_text_source_asr_is_marked() -> None:
    backend = FakeBackend({1.0: "はい"})
    item = make_item("はい", 1.0, text_source="asr")
    stage_with(backend).process([item])
    assert item.metrics["asr.text_source"] == "asr"
    assert item.decisions[-1].detail["comparison"] == "asr_vs_asr"


def test_without_reading_falls_back_to_raw_cer() -> None:
    # simple_reading cannot read kanji -> no reading CER; raw CER decides (max_raw_cer).
    backend = FakeBackend({1.0: "今日は良い天気", 2.0: "明日は雨"})
    good = make_item("今日はいい天気", 1.0)
    bad = make_item("今日はいい天気", 2.0)
    stage = stage_with(backend, max_raw_cer=0.3)
    stage.process([good, bad])
    assert "asr.cer_reading" not in good.metrics
    assert good.metrics["asr.cer_basis"] == "raw"
    assert good.metrics["asr.cer_raw"] == pytest.approx(1 / 7)
    assert not good.rejected
    assert bad.rejection is not None and bad.rejection.reason == "asr_mismatch"
    assert bad.rejection.detail["basis"] == "raw"


def test_without_reading_skip_mode_does_not_judge() -> None:
    backend = FakeBackend({2.0: "明日は雨"})
    item = make_item("今日はいい天気", 2.0)
    stage_with(backend, without_reading="skip").process([item])
    assert not item.rejected
    assert item.metrics["asr.cer_basis"] == "none"
    assert "asr.cer_raw" in item.metrics
    assert item.decisions[-1].detail["judged"] is False


def test_no_reading_fn_uses_raw_cer() -> None:
    backend = FakeBackend({1.0: "こんにちは"})
    item = make_item("こんにちは", 1.0)
    stage = AsrStage(AsrConfig(), backend=backend, reading_fn=lambda t: None)
    stage.process([item])
    assert item.metrics["asr.cer_basis"] == "raw"
    assert not item.rejected


def test_too_long_is_rejected_without_asr() -> None:
    backend = FakeBackend({})
    item = make_item("あ", 31.0)
    stage_with(backend).process([item])
    rej = item.rejection
    assert rej is not None and rej.reason == "too_long_for_asr"
    assert backend.batches == []


def test_resamples_to_16k_and_batches_sorted_by_length() -> None:
    seconds = [1.0, 3.0, 2.0, 1.5, 2.5]
    backend = FakeBackend({s: "あ" for s in seconds})
    items = [make_item("あ", s) for s in seconds]
    stage_with(backend, batch_size=2).process(items)
    assert all(not it.rejected for it in items)
    lengths = [n for b in backend.batches for n in b]
    assert lengths == sorted(lengths, reverse=True)
    assert [len(b) for b in backend.batches] == [2, 2, 1]
    assert lengths[0] == 3 * ASR_SAMPLE_RATE
    # item.audio itself is not changed
    assert items[0].sample_rate == SR and len(items[0].audio) == SR


def test_backend_failure_is_isolated_per_item() -> None:
    backend = FakeBackend({1.0: "あ", 2.0: "い"}, fail_on={2.0})
    a, b = make_item("あ", 1.0), make_item("い", 2.0)
    stage_with(backend, batch_size=4).process([a, b])
    assert not a.rejected
    rej = b.rejection
    assert rej is not None and rej.reason == "asr_failed"
    assert "cannot decode" in rej.detail["error"]


def test_timings_accumulate() -> None:
    backend = FakeBackend({1.0: "あ"})
    stage = stage_with(backend)
    stage.process([make_item("あ", 1.0)])
    first = stage.timings["asr"]
    stage.process([make_item("あ", 1.0)])
    assert stage.timings["asr"] >= first >= 0.0
    assert stage.audio_seconds == pytest.approx(2.0)


def test_disabled_and_empty() -> None:
    backend = FakeBackend({})
    item = make_item("あ", 1.0)
    stage_with(backend, enabled=False).process([item])
    assert item.decisions == [] and backend.batches == []
    stage_with(backend).process([])


def test_default_reading_fn_comes_from_analyzer() -> None:
    backend = FakeBackend({1.0: "コンニチハ"})
    stage = AsrStage(AsrConfig(analyzer="simple"), backend=backend)
    item = make_item("こんにちは", 1.0)
    stage.process([item])
    assert item.metrics["asr.cer_reading"] == 0.0
    assert item.metrics["asr.analyzer"] == "simple"


# -- real model ----------------------------------------------------------------------


def _cached_whisper() -> str | None:
    from huggingface_hub import try_to_load_from_cache

    for model_id in ("openai/whisper-tiny", "openai/whisper-base"):
        path = try_to_load_from_cache(model_id, "model.safetensors")
        if isinstance(path, str):
            return model_id
    return None


@pytest.mark.slow
def test_transformers_whisper_backend_runs() -> None:
    model_id = _cached_whisper()
    if model_id is None:
        pytest.skip("no Whisper weights cached (openai/whisper-tiny or -base)")
    backend = TransformersWhisperBackend(model_id, device="cpu", batch_size=2)
    rng = np.random.default_rng(0)
    batch = [
        (0.01 * rng.standard_normal(ASR_SAMPLE_RATE)).astype(np.float32),
        np.zeros(ASR_SAMPLE_RATE * 2, dtype=np.float32),
        (0.01 * rng.standard_normal(ASR_SAMPLE_RATE // 2)).astype(np.float32),
    ]
    out = backend.transcribe(batch)
    assert len(out) == 3 and all(isinstance(t, str) for t in out)


class _FakeFeatures:
    def __init__(self, n: int) -> None:
        self.input_features = self
        self.n = n

    def to(self, *args: object, **kwargs: object) -> _FakeFeatures:
        return self


class _FakeProcessor:
    def __init__(self, accepts_device: bool = True) -> None:
        self.accepts_device = accepts_device
        self.calls: list[dict[str, object]] = []

    def __call__(self, chunk: list[np.ndarray], **kwargs: object) -> _FakeFeatures:
        if "device" in kwargs and not self.accepts_device:
            raise TypeError("unexpected keyword argument 'device'")
        self.calls.append(dict(kwargs))
        return _FakeFeatures(len(chunk))

    def batch_decode(self, ids: list[str], skip_special_tokens: bool = True) -> list[str]:
        return list(ids)


class _FakeModel:
    def generate(self, inputs: _FakeFeatures, **kwargs: object) -> list[str]:
        return [f"t{i}" for i in range(inputs.n)]


def _bare_backend(device: str, processor: _FakeProcessor) -> TransformersWhisperBackend:
    import torch

    b = object.__new__(TransformersWhisperBackend)
    b.device = device
    b.dtype = torch.float32
    b.batch_size = 2
    b.generate_kwargs = {}
    b.processor = processor
    b.model = _FakeModel()
    b._torch = torch
    b._feature_device = None
    return b


@pytest.mark.parametrize(
    ("device", "expected"), [("cuda", "cuda"), ("cuda:1", "cuda:1"), ("cpu", None)]
)
def test_whisper_features_are_computed_on_the_gpu(device: str, expected: str | None) -> None:
    proc = _FakeProcessor()
    b = _bare_backend(device, proc)
    out = b.transcribe([np.zeros(1600, np.float32)] * 3)
    assert out == ["t0", "t1", "t0"]
    assert [c.get("device") for c in proc.calls] == [expected, expected]


def test_whisper_features_fall_back_when_processor_has_no_device_arg() -> None:
    proc = _FakeProcessor(accepts_device=False)
    b = _bare_backend("cuda", proc)
    assert b.transcribe([np.zeros(1600, np.float32)] * 3) == ["t0", "t1", "t0"]
    assert all("device" not in c for c in proc.calls)
