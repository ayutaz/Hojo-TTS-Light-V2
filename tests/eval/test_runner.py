"""End-to-end runner / report / CLI with a mock ASR (no model download)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from hojo_jp.eval.audio import save_audio
from hojo_jp.eval.cli import main
from hojo_jp.eval.config import EvalConfig, load_config
from hojo_jp.eval.manifest import EvalItem, EvalSet, save_eval_set
from hojo_jp.eval.report import compare_reports, import_cutetts_metrics, render_markdown
from hojo_jp.eval.runner import run_evaluation

SR = 16000


def _tone(seconds: float, *, silence_tail: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    wav = 0.3 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    return np.concatenate([wav, np.zeros(int(silence_tail * SR), dtype=np.float32)])


@pytest.fixture()
def eval_set_path(tmp_path: Path) -> Path:
    items = (
        EvalItem(
            id="n-000",
            text="今日は良い天気です。",
            category="normal",
            target_audio="real/n-000.wav",
        ),
        EvalItem(id="d-000", text="価格は千二百八十円です。", category="number", subset="ood"),
        EvalItem(id="s-000", text="はい。", category="short"),
    )
    path = tmp_path / "set.json"
    save_eval_set(EvalSet(name="toy", version="1", items=items), path)
    return path


MAPPING = {
    "n-000": "今日は良い天気です",
    "d-000": "価格は1280円",  # truncated end ("です" missing)
    "s-000": "はいはいはいはいはい",  # repetition
}


def _config(tmp_path: Path, eval_set_path: Path, **over: Any) -> EvalConfig:
    raw: dict[str, Any] = {
        "experiment_id": "toy-run",
        "eval_set": str(eval_set_path),
        "mode": "audio_dir",
        "audio_dir": str(tmp_path / "gen"),
        "data_root": str(tmp_path),
        "output_dir": str(tmp_path / "out"),
        "system": {"name": "toy", "checkpoint": "ckpt-1", "frontend": "none"},
        "asr": {"primary": {"backend": "mock", "mapping": MAPPING}},
        "metrics": {"reading_converter": None, "max_duration_s": 20.0},
    }
    raw.update(over)
    return EvalConfig.from_dict(raw)


def _write_gen(tmp_path: Path) -> None:
    save_audio(tmp_path / "gen" / "n-000.wav", _tone(1.0), SR)
    save_audio(tmp_path / "gen" / "d-000.wav", _tone(1.0, silence_tail=2.0), SR)
    # s-000 is missing on purpose -> generation_failed


def test_audio_dir_mode(tmp_path: Path, eval_set_path: Path) -> None:
    _write_gen(tmp_path)
    save_audio(tmp_path / "real" / "n-000.wav", _tone(1.2), SR)
    report = run_evaluation(_config(tmp_path, eval_set_path))
    rows = {r["id"]: r for r in report["rows"]}
    assert rows["n-000"]["cer"] == pytest.approx(0.0)
    assert rows["n-000"]["duration_ratio"] == pytest.approx(1.0 / 1.2, rel=1e-3)
    assert "truncated_end" in rows["d-000"]["flags"]
    assert "long_trailing_silence" in rows["d-000"]["flags"]
    assert rows["s-000"]["status"] == "error"
    assert rows["s-000"]["flags"] == ["generation_failed"]
    s = report["summary"]["overall"]
    assert s["n_rows"] == 3 and s["n_ok"] == 2
    assert set(report["summary"]["by_category"]) == {"normal", "number", "short"}
    meta = report["meta"]
    assert meta["experiment_id"] == "toy-run"
    assert meta["eval_set"]["sha256"] and meta["eval_set"]["n_items"] == 3
    assert meta["system"]["frontend"] == "none" and meta["system"]["checkpoint"] == "ckpt-1"
    assert "commit" in meta["git"]
    assert meta["asr"]["primary"]["backend"] == "mock"
    out = Path(report["meta"]["output_dir"])
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["meta"]["experiment_id"]
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "toy-run" in md and "number" in md and "95%" in md


def test_frontend_is_required(tmp_path: Path, eval_set_path: Path) -> None:
    with pytest.raises(ValueError, match="frontend"):
        _config(tmp_path, eval_set_path, system={"name": "x"})


def test_real_mode_uses_target_audio_and_skips_items_without_it(
    tmp_path: Path, eval_set_path: Path
) -> None:
    save_audio(tmp_path / "real" / "n-000.wav", _tone(1.0), SR)
    report = run_evaluation(_config(tmp_path, eval_set_path, mode="real"))
    assert [r["id"] for r in report["rows"]] == ["n-000"]
    assert report["rows"][0]["cer"] == pytest.approx(0.0)


def test_synth_mode_with_dummy_synth_writes_audio_and_perf(
    tmp_path: Path, eval_set_path: Path
) -> None:
    cfg = _config(
        tmp_path,
        eval_set_path,
        mode="synth",
        synth={"spec": "dummy", "options": {}, "seed": 42, "perf": {"n": 2, "warmup": 0}},
    )
    report = run_evaluation(cfg)
    out = Path(report["meta"]["output_dir"])
    assert (out / "audio" / "n-000.wav").exists()
    assert all(r["status"] == "ok" for r in report["rows"])
    assert report["perf"]["summary"]["n_ok"] == 2
    assert "rtf_mean" in report["perf"]["summary"]
    assert report["rows"][0]["synth_wall_s"] > 0


def test_limit_and_hash_pin(tmp_path: Path, eval_set_path: Path) -> None:
    _write_gen(tmp_path)
    report = run_evaluation(_config(tmp_path, eval_set_path, limit=1))
    assert len(report["rows"]) == 1
    with pytest.raises(ValueError):
        run_evaluation(_config(tmp_path, eval_set_path, eval_set_sha256="0" * 64))


def test_compare_reports_pairs_by_id(tmp_path: Path, eval_set_path: Path) -> None:
    _write_gen(tmp_path)
    a = run_evaluation(_config(tmp_path, eval_set_path, output_dir=str(tmp_path / "a")))
    better = dict(MAPPING, **{"d-000": "価格は千二百八十円です"})
    b = run_evaluation(
        _config(
            tmp_path,
            eval_set_path,
            experiment_id="toy-b",
            output_dir=str(tmp_path / "b"),
            asr={"primary": {"backend": "mock", "mapping": better}},
        )
    )
    md = compare_reports([a, b], metrics=("cer",))
    assert "toy-run" in md and "toy-b" in md
    assert "paired" in md.lower()
    assert render_markdown(a).startswith("#")


def test_import_cutetts_metrics(tmp_path: Path) -> None:
    payload = {
        "label": "m4h-prosody",
        "asr_model": "kotoba-tech/kotoba-whisper-v2.0",
        "eval_set_sha256": "ab" * 32,
        "settings": {"mode": "voice_clone", "seed": 42},
        "rows": [
            {
                "subset": "in_domain",
                "index": 0,
                "text": "あ",
                "status": "ok",
                "cer": 0.1,
                "cer_reading": 0.05,
                "seconds": 1.0,
            },
            {
                "subset": "in_domain",
                "index": 1,
                "text": "い",
                "status": "ok",
                "cer": 0.3,
                "cer_reading": 0.15,
                "seconds": 1.0,
            },
        ],
    }
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    rep = import_cutetts_metrics(path, frontend="accent")
    assert rep["rows"][0]["id"] == "in_domain-000"
    assert rep["summary"]["overall"]["cer_reading"]["mean"] == pytest.approx(0.1)
    assert rep["meta"]["system"]["frontend"] == "accent"


def test_cli_end_to_end(tmp_path: Path, eval_set_path: Path) -> None:
    _write_gen(tmp_path)
    cfg = _config(tmp_path, eval_set_path).to_dict()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    assert load_config(cfg_path).experiment_id == "toy-run"
    assert main(["--config", str(cfg_path)]) == 0
    report_path = tmp_path / "out" / "report.json"
    assert report_path.exists()
    assert main(["--compare", str(report_path), str(report_path), "--metric", "cer"]) == 0


@pytest.mark.parametrize("path", sorted(Path("configs/eval").glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_parse(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.system["frontend"]


def test_synth_text_is_fed_to_the_model_but_text_is_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Derived sets (katakana, Mecari C/D) feed ``synth_text``; CER stays on ``text``."""
    import hojo_jp.eval.synth as synth_mod

    seen: list[str] = []

    class Recorder:
        sample_rate = SR

        def __call__(self, text: str, **_: Any) -> np.ndarray:
            seen.append(text)
            return _tone(1.0)

    monkeypatch.setattr(synth_mod, "load_synthesizer", lambda *a, **k: Recorder())
    item = EvalItem(
        id="n-000", text="今日は良い天気です。", synth_text="キョ'ーワ/ヨ'イ/テ'ンキデス"
    )
    path = tmp_path / "set.json"
    save_eval_set(EvalSet(name="toy_D", version="1", items=(item,)), path)
    report = run_evaluation(
        _config(tmp_path, path, mode="synth", synth={"spec": "dummy", "options": {}, "seed": 1})
    )
    assert seen == ["キョ'ーワ/ヨ'イ/テ'ンキデス"]
    row = report["rows"][0]
    assert row["text"] == "今日は良い天気です。"
    assert row["synth_text"] == "キョ'ーワ/ヨ'イ/テ'ンキデス"


def test_eval_item_round_trips_synth_text() -> None:
    item = EvalItem(id="a", text="今日", synth_text="キョー")
    assert EvalItem.from_dict(item.to_dict()) == item
    assert "synth_text" not in EvalItem(id="b", text="x").to_dict()
