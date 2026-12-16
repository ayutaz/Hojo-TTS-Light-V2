"""In-training reading-CER eval hook (CPU only, fake synthesizer / mock ASR, no downloads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from hojo_jp.eval.chunking import split_text
from hojo_jp.train.config import load_config
from hojo_jp.train.hooks import EvalContext
from hojo_jp.train.precision import PrecisionPolicy
from hojo_jp.train.trainer import Trainer
from hojo_jp.train.tts_eval import (
    AsrRunner,
    ChunkedSynthesizer,
    Condition,
    HojoArSynthesizer,
    ReadingCerEvalHook,
    bind_inference_sampling,
    package_guidance,
    summarize,
)

REPO = Path(__file__).resolve().parents[2]
EVAL_SET = str(REPO / "data" / "eval" / "hojo_ja_cat_v1_D.json")


class FakeSynth:
    """Silence whose length follows the input; fails on a chosen id."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.calls: list[tuple[str, int]] = []

    def __call__(
        self, model: nn.Module, text: str, ref: str, seed: int, ctx: EvalContext
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        self.calls.append((text, seed))
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("boom")
        wav = np.full(800 * max(1, len(text)), 0.01, dtype=np.float32)
        return wav, 16000, {"frames": len(text), "stop_reason": "stop_at_3_p0.9"}


def _ctx(tmp_path: Path, step: int = 500, max_steps: int = 1000) -> EvalContext:
    return EvalContext(
        step=step,
        model=nn.Linear(1, 1),
        device=torch.device("cpu"),
        precision=PrecisionPolicy("fp32", torch.device("cpu"), None, False),
        output_dir=tmp_path / "run" / "eval" / f"step-{step:08d}",
        is_main_process=True,
        config={"run": {"max_steps": max_steps}},
    )


@pytest.fixture
def ref_wav(tmp_path: Path) -> str:
    path = tmp_path / "ref.wav"
    path.write_bytes(b"RIFF")  # only existence is checked by the hook
    return str(path)


def _mock_asr(kind: str) -> dict[str, Any]:
    """D: perfect transcript (the original text); raw: empty transcript."""
    data = json.loads(Path(EVAL_SET).read_text(encoding="utf-8"))
    mapping = {f"D:{it['id']}": it["text"] for it in data["items"]}
    return {"backend": "mock", "mapping": mapping if kind == "perfect" else {}}


def test_condition_validation() -> None:
    with pytest.raises(ValueError):
        Condition(name="x", input="bogus")
    with pytest.raises(ValueError):
        Condition(name="a/b")


def test_quick_selection_is_stratified_and_full_schedule(ref_wav: str) -> None:
    hook = ReadingCerEvalHook(
        EVAL_SET,
        reference_audio=ref_wav,
        asr={"backend": "mock"},
        reading_converter=None,
        quick_per_category=5,
        full_every=5000,
        synthesizer=FakeSynth(),
    )
    cond = hook.conditions[0]
    quick = hook._items(cond, 5)
    cats: dict[str, int] = {}
    for it in quick:
        cats[it.category] = cats.get(it.category, 0) + 1
    assert len(quick) == 30 and set(cats.values()) == {5} and len(cats) == 6
    assert len(hook._items(cond, None)) == 120
    assert not hook.is_full(500, 120000)
    assert hook.is_full(5000, 120000) and hook.is_full(120000, 120000)
    assert ReadingCerEvalHook(
        EVAL_SET, reference_audio=ref_wav, asr={"backend": "mock"}, synthesizer=FakeSynth()
    ).is_full(500, None)


def test_hook_scores_conditions_and_writes_logs(tmp_path: Path, ref_wav: str) -> None:
    synth = FakeSynth(fail_on="マ'ドオ")  # normal-000, D input only
    hook = ReadingCerEvalHook(
        EVAL_SET,
        reference_audio=ref_wav,
        asr=_mock_asr("perfect"),
        reading_converter=None,
        quick_per_category=2,
        save_audio=3,
        synthesizer=synth,
        bind_sampling=False,
    )
    ctx = _ctx(tmp_path)
    out = hook(ctx)
    assert out is not None
    # D: 12 items, 1 synthesis error -> CER 1.0 for that one, 0 for the rest.
    assert out["D/n"] == 12
    assert out["D/cer"] == pytest.approx(1 / 12)
    assert out["D/error_rate"] == pytest.approx(1 / 12)
    assert out["raw/cer"] == pytest.approx(1.0)  # empty transcripts
    assert out["D/stop_fail_rate"] == 0.0 and out["full"] == 0.0
    assert "D/cer_reading" not in out  # no converter -> not computed, not faked
    # inputs: D feeds synth_text, raw feeds the original text; seeds are per item
    texts = [t for t, _ in synth.calls]
    assert "窓を開けると、冷たい風が部屋に入ってきた。" in texts
    assert any("'" in t for t in texts)
    assert synth.calls[0][1] == 42 and synth.calls[1][1] == 43

    log = (tmp_path / "run" / "eval_reading.jsonl").read_text(encoding="utf-8").splitlines()
    recs = [json.loads(line) for line in log]
    assert [r["condition"] for r in recs] == ["D", "raw"]
    assert recs[0]["step"] == 500 and recs[0]["full"] is False
    rows = (ctx.output_dir / "rows_D.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 12 and "error" in json.loads(rows[0])
    # first 3 rows per condition, minus the failed one for D
    assert len(list((ctx.output_dir / "audio" / "D").glob("*.wav"))) == 2
    assert len(list((ctx.output_dir / "audio" / "raw").glob("*.wav"))) == 3


def test_hook_reading_cer_with_pyopenjtalk(tmp_path: Path, ref_wav: str) -> None:
    pytest.importorskip("pyopenjtalk")
    hook = ReadingCerEvalHook(
        EVAL_SET,
        conditions=[{"name": "D", "input": "synth_text"}],
        reference_audio=ref_wav,
        asr=_mock_asr("perfect"),
        limit=3,
        save_audio=0,
        synthesizer=FakeSynth(),
        bind_sampling=False,
    )
    out = hook(_ctx(tmp_path))
    assert out is not None and out["D/cer_reading"] == pytest.approx(0.0)
    assert out["D/cer_reading_ci_hi"] == pytest.approx(0.0)


def test_non_main_process_skips(tmp_path: Path, ref_wav: str) -> None:
    hook = ReadingCerEvalHook(
        EVAL_SET, reference_audio=ref_wav, asr={"backend": "mock"}, synthesizer=FakeSynth()
    )
    ctx = _ctx(tmp_path)
    ctx.is_main_process = False
    assert hook(ctx) is None


def test_summarize_counts_failures() -> None:
    rows = [
        {
            "category": "a",
            "hypothesis": "x",
            "cer": 0.2,
            "cer_reading": 0.1,
            "cer_numeric": 0.2,
            "stop_reason": "stop_at_10_p0.5",
            "duration_s": 2.0,
            "synth_s": 0.5,
        },
        {
            "category": "b",
            "hypothesis": "y",
            "cer": 0.4,
            "cer_reading": 0.3,
            "cer_numeric": 0.4,
            "stop_reason": "text_budget_80_max_stop_p0.1",
            "duration_s": 6.0,
            "synth_s": 1.5,
        },
        {"category": "b", "error": "boom", "synth_s": 0.0},
    ]
    s = summarize(rows)
    assert s["n"] == 3
    assert s["cer_reading"] == pytest.approx((0.1 + 0.3 + 1.0) / 3)
    assert s["cer_reading/a"] == pytest.approx(0.1)
    assert s["cer_reading/b"] == pytest.approx(0.65)
    assert s["stop_fail_rate"] == pytest.approx(0.5)
    assert s["error_rate"] == pytest.approx(1 / 3)
    assert s["synth_rtf"] == pytest.approx(2.0 / 8.0)


def test_asr_runner_non_hf_backend() -> None:
    runner = AsrRunner({"backend": "mock", "mapping": {"k1": "あ"}}, offload=True, batch_size=2)
    with runner.on_device():
        assert runner.transcribe([np.zeros(10), np.zeros(10)], 16000, ["k1", "k2"]) == ["あ", ""]


def test_package_guidance(tmp_path: Path) -> None:
    assert package_guidance(None) == 2.0
    (tmp_path / "config.json").write_text(json.dumps({"inference_defaults": {"cfg_strength": 1.5}}))
    assert package_guidance(str(tmp_path)) == 1.5


def test_bind_inference_sampling_restores_head() -> None:
    from model.modeling.sampling import get_sampler_compile_mode

    class Head(nn.Module):
        def sample(self, z: torch.Tensor, distilled_cfg_strength: float | None = None) -> Any:
            return distilled_cfg_strength

    model = nn.Module()
    model.audio_diffusion_head = Head()
    mode = get_sampler_compile_mode()
    with bind_inference_sampling(model, guidance=1.25) as g:
        assert g == 1.25
        assert model.audio_diffusion_head.sample(torch.zeros(1)) == 1.25
        assert get_sampler_compile_mode() == "eager"
    assert "sample" not in model.audio_diffusion_head.__dict__
    assert model.audio_diffusion_head.sample(torch.zeros(1)) is None
    assert get_sampler_compile_mode() == mode


def test_dummy_trainer_calls_reading_hook(tmp_path: Path, ref_wav: str) -> None:
    """configs/train/dummy.yaml + the hook from the config: called every N steps and at the end."""
    hook_cfg = {
        "target": "hojo_jp.train.tts_eval:ReadingCerEvalHook",
        "kwargs": {
            "eval_set": EVAL_SET,
            "reference_audio": ref_wav,
            "asr": {"backend": "mock"},
            "reading_converter": None,
            "quick_per_category": 1,
            "full_every": 0,
            "save_audio": 1,
            "synthesizer": "tests.train.test_tts_eval:FakeSynth",
            "bind_sampling": False,
        },
    }
    overrides = [
        f"run.output_dir={tmp_path / 'run'}",
        "run.max_steps=4",
        "device=cpu",
        "precision.mode=fp32",
        "log.tensorboard=false",
        "checkpoint.every=0",
        "checkpoint.resume=none",
        "eval.every=2",
        "eval.at_end=true",
        "eval.hooks=" + json.dumps([hook_cfg]),
    ]
    cfg = load_config(REPO / "configs" / "train" / "dummy.yaml", overrides)
    result = Trainer(cfg).fit()
    assert result.status == "completed"
    rows = [
        json.loads(line)
        for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
        if line.strip()
    ]
    evals = [r for r in rows if r.get("kind") == "eval"]
    assert [r["step"] for r in evals] == [2, 4]
    assert evals[0]["eval/D/n"] == 6 and evals[-1]["eval/full"] == 1.0  # last step: full
    assert evals[-1]["eval/D/n"] == 120
    recs = (tmp_path / "run" / "eval_reading.jsonl").read_text().splitlines()
    assert len(recs) == 4  # 2 evals x 2 conditions
    assert (tmp_path / "run" / "eval" / "step-00000002" / "rows_raw.jsonl").is_file()


# -- chunked synthesis (chunk_max_chars) ---------------------------------------------------------


def _rows(ctx: EvalContext, name: str) -> list[dict[str, Any]]:
    path = ctx.output_dir / f"rows_{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r.pop("synth_s")  # wall time
    return rows


def test_hook_without_chunking_is_unchanged(tmp_path: Path, ref_wav: str) -> None:
    """chunk_max_chars=None: same synthesizer object, same calls, same rows and log as before."""
    common: dict[str, Any] = {
        "reference_audio": ref_wav,
        "asr": _mock_asr("perfect"),
        "reading_converter": None,
        "quick_per_category": 2,
        "save_audio": 0,
        "bind_sampling": False,
    }
    old_synth, new_synth = FakeSynth(), FakeSynth()
    old = ReadingCerEvalHook(EVAL_SET, synthesizer=old_synth, **common)
    new = ReadingCerEvalHook(EVAL_SET, synthesizer=new_synth, chunk_max_chars=None, **common)
    assert new.chunking is None and new.synth is new_synth
    ctx_old, ctx_new = _ctx(tmp_path / "a"), _ctx(tmp_path / "b")
    out_old, out_new = old(ctx_old), new(ctx_new)
    assert out_old is not None and out_new is not None

    def stable(out: dict[str, float]) -> dict[str, float]:  # drop wall-time metrics
        return {
            k: v for k, v in out.items() if not k.endswith(("time_s", "synth_s", "asr_s", "rtf"))
        }

    assert stable(out_new) == stable(out_old)
    assert new_synth.calls == old_synth.calls
    assert _rows(ctx_new, "D") == _rows(ctx_old, "D")
    assert _rows(ctx_new, "raw") == _rows(ctx_old, "raw")
    rec = json.loads(
        (tmp_path / "b" / "run" / "eval_reading.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert "chunking" not in rec and "n_chunks_mean" not in rec


def test_hook_with_chunking_splits_long_inputs(tmp_path: Path, ref_wav: str) -> None:
    synth = FakeSynth()
    hook = ReadingCerEvalHook(
        EVAL_SET,
        reference_audio=ref_wav,
        asr={"backend": "mock"},
        reading_converter=None,
        save_audio=0,
        synthesizer=synth,
        bind_sampling=False,
        chunk_max_chars=40,
        chunk_sentence_gap_s=0.1,
        chunk_clause_gap_s=0.05,
    )
    assert isinstance(hook.synth, ChunkedSynthesizer) and hook.synth.inner is synth
    ctx = _ctx(tmp_path)
    out = hook(ctx)
    assert out is not None
    data = json.loads(Path(EVAL_SET).read_text(encoding="utf-8"))["items"]
    rows = _rows(ctx, "D")
    for idx, (it, row) in enumerate(zip(data, rows, strict=True)):
        expected = split_text(it["synth_text"], 40)
        assert row["n_chunks"] == len(expected)
        assert [c["text"] for c in row["chunks"]] == [c.text for c in expected]
        assert row["chunks"][0]["seed"] == 42 + idx  # chunk 0 keeps the sentence's seed
        assert row["stop_reason"].startswith("stop_at")
        if it["category"] != "long":
            assert row["n_chunks"] == 1 and row["chunks"][0]["text"] == it["synth_text"]
    # every chunk was synthesized on its own; long sentences are not passed whole
    texts = [t for t, _ in synth.calls]
    assert not any(it["synth_text"] in texts for it in data if it["category"] == "long")
    assert out["D/n_chunks_mean"] > 1.0 and out["D/chunk_stop_fail_rate"] == 0.0
    rec = json.loads(
        (tmp_path / "run" / "eval_reading.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert rec["chunking"]["chunk_max_chars"] == 40
    assert rec["chunking"]["chunk_clause_end"] == "none"


def test_hojo_ar_synthesizer_chunking_option(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []

    def fake_one(
        self: HojoArSynthesizer, model: Any, text: str, ref: str, seed: int, ctx: Any
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        calls.append((text, seed))
        return np.ones(len(text), np.float32), 100, {"frames": 1, "stop_reason": "stop_at_1_p1"}

    monkeypatch.setattr(HojoArSynthesizer, "_synthesize_one", fake_one)
    items = json.loads(Path(EVAL_SET).read_text(encoding="utf-8"))["items"]
    long_d = next(it["synth_text"] for it in items if it["category"] == "long")
    plain = HojoArSynthesizer()
    assert plain.chunking is None
    wav, sr, info = plain(nn.Linear(1, 1), long_d, "ref.wav", 5, None)  # type: ignore[arg-type]
    assert calls == [(long_d, 5)] and wav.size == len(long_d)
    assert info == {"frames": 1, "stop_reason": "stop_at_1_p1"}  # unchanged info

    calls.clear()
    chunked = HojoArSynthesizer(chunk_max_chars=40, chunk_sentence_gap_s=0, chunk_clause_gap_s=0)
    wav, sr, info = chunked(nn.Linear(1, 1), long_d, "ref.wav", 5, None)  # type: ignore[arg-type]
    assert [t for t, _ in calls] == [c.text for c in split_text(long_d, 40)]
    assert calls[0][1] == 5 and info["n_chunks"] == len(calls) > 1
    assert wav.size == sum(len(t) for t, _ in calls)
