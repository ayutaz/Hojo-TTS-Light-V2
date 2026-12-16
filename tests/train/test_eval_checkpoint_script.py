"""scripts/eval_checkpoint_chunking.py: checkpoint を分割合成あり・なしで評価する（CPU、ダミー）。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from hojo_jp.train.config import load_config
from hojo_jp.train.trainer import Trainer

REPO = Path(__file__).resolve().parents[2]
EVAL_SET = str(REPO / "data" / "eval" / "hojo_ja_cat_v1_D.json")


def _script() -> ModuleType:
    name = "eval_checkpoint_chunking_script"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO / "scripts" / "eval_checkpoint_chunking.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_hook_kwargs_from_the_j1_config() -> None:
    mod = _script()
    cfg = yaml.safe_load((REPO / "configs" / "train" / "j1_prod.yaml").read_text(encoding="utf-8"))
    base = mod.reading_hook_kwargs(cfg)
    assert base["quick_per_category"] == 5
    kw = mod.offline_hook_kwargs(
        {**base, "chunk_max_chars": 30},
        conditions=["D"],
        save_audio=2,
        asr_device="cuda:1",
        reference_audio="/tmp/ref.wav",
    )
    assert kw["quick_per_category"] is None and kw["full_every"] == 0
    assert kw["conditions"] == [{"name": "D", "input": "synth_text"}]
    assert kw["save_audio"] == 2 and kw["asr"]["device"] == "cuda:1"
    assert kw["reference_audio"] == "/tmp/ref.wav"
    assert "chunk_max_chars" not in kw  # 学習中の設定は外して variant ごとに付け直す
    assert base["asr"]["device"] == "cuda"  # 元の dict は書き換えない
    with pytest.raises(ValueError):
        mod.offline_hook_kwargs(base, conditions=["nope"])
    with pytest.raises(ValueError):
        mod.reading_hook_kwargs({"eval": {"hooks": []}})

    assert mod.variant_kwargs(kw, 0) == ("nochunk", kw)
    label, v = mod.variant_kwargs(kw, 40, clause_end="period", sentence_gap_s=0.3)
    assert label == "chunk40_period"
    assert v["chunk_max_chars"] == 40 and v["chunk_clause_end"] == "period"
    assert v["chunk_sentence_gap_s"] == 0.3 and "chunk_clause_gap_s" not in v


def test_build_model_rejects_foreign_tensors() -> None:
    import torch

    mod = _script()
    cfg = {"model": {"target": "torch.nn:Linear", "kwargs": {"in_features": 2, "out_features": 2}}}
    weight = torch.full((2, 2), 3.0)
    model = mod.build_model(cfg, {"weight": weight}, "trainable")
    assert torch.equal(model.weight, weight) and not model.weight.requires_grad
    with pytest.raises(ValueError):
        mod.build_model(cfg, {"weight": weight, "other": weight}, "trainable")


def _train_dummy_with_checkpoint(tmp_path: Path, ref_wav: str) -> Path:
    hook_cfg = {
        "target": "hojo_jp.train.tts_eval:ReadingCerEvalHook",
        "kwargs": {
            "eval_set": EVAL_SET,
            "reference_audio": ref_wav,
            "asr": {"backend": "mock"},
            "reading_converter": None,
            "quick_per_category": 1,
            "save_audio": 1,
            "synthesizer": "tests.train.test_tts_eval:FakeSynth",
            "bind_sampling": False,
        },
    }
    overrides = [
        f"run.output_dir={tmp_path / 'run'}",
        "run.max_steps=2",
        "device=cpu",
        "precision.mode=fp32",
        "log.tensorboard=false",
        "checkpoint.every=2",
        "checkpoint.resume=none",
        "eval.every=0",
        "eval.at_end=false",
        "eval.hooks=" + json.dumps([hook_cfg]),
    ]
    cfg = load_config(REPO / "configs" / "train" / "dummy.yaml", overrides)
    assert Trainer(cfg).fit().status == "completed"
    ckpt = tmp_path / "run" / "checkpoints" / "step-00000002.pt"
    assert ckpt.is_file()
    return ckpt


def test_main_evaluates_a_checkpoint_with_and_without_chunking(tmp_path: Path) -> None:
    mod = _script()
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF")
    ckpt = _train_dummy_with_checkpoint(tmp_path, str(ref))
    out = tmp_path / "offline"
    code = mod.main(
        [
            "--checkpoint",
            str(ckpt.parent),  # ディレクトリなら最新
            "--chunk-max-chars",
            "0",
            "40",
            "--device",
            "cpu",
            "--conditions",
            "D",
            "--save-audio",
            "0",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    for label in ("nochunk", "chunk40"):
        recs = (out / label / "eval_reading.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(recs) == 1  # D だけ
        rec: dict[str, Any] = json.loads(recs[0])
        assert rec["n"] == 120 and rec["full"] is True and rec["step"] == 2
        rows = (out / label / "eval" / "step-00000002" / "rows_D.jsonl").read_text("utf-8")
        assert len(rows.splitlines()) == 120
    assert "chunking" not in json.loads((out / "nochunk" / "eval_reading.jsonl").read_text("utf-8"))
    summary = [json.loads(x) for x in (out / "summary.jsonl").read_text("utf-8").splitlines()]
    assert [s["variant"] for s in summary] == ["nochunk", "chunk40"]
    assert summary[0]["chunking"] is None and summary[1]["chunking"]["chunk_max_chars"] == 40
    assert summary[1]["metrics"]["D/n_chunks_mean"] > 1.0
    table = (out / "summary.md").read_text("utf-8")
    assert "| nochunk | D |" in table and "| chunk40 | D |" in table
    # 学習の出力（<run>/eval_reading.jsonl、<run>/eval/）には書かない
    assert not (tmp_path / "run" / "eval_reading.jsonl").exists()


def test_subset_eval_set(tmp_path: Path) -> None:
    from hojo_jp.eval.manifest import load_eval_set

    mod = _script()
    path = mod.subset_eval_set(EVAL_SET, ["long"], tmp_path / "subset.json")
    sub = load_eval_set(path)
    assert len(sub.items) == 20 and {it.category for it in sub.items} == {"long"}
