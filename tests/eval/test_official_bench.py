"""公式 CLI ベンチ（hojo_jp.eval.official_bench）。本物の infer.py は使わず偽 script で確かめる。"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hojo_jp.eval import official_bench as ob
from hojo_jp.eval.manifest import EvalItem, EvalSet, save_eval_set

REPO = Path(__file__).resolve().parents[2]

# 公式 CLI の --perf_log の出力を真似る。text に "FAIL" があれば rc=3、"NOSTOP" があれば
# 停止ヘッドで止まらなかった扱い。rtf = len(text) / 10、first_pcm = len(text) * 10 ms。
_FAKE = r"""
import argparse, json, sys
p = argparse.ArgumentParser()
for a in ("--hf_model", "--text", "--reference_audio", "--output_path", "--diffusion_steps", "--seed"):
    p.add_argument(a, required=True)
p.add_argument("--perf_log", action="store_true")
p.add_argument("--max_decode_length", default="750")
args = p.parse_args()
assert args.perf_log and args.diffusion_steps == "1"
print("[infer_qwtts_rvq] Warm-up complete in 0.1s. Starting measured requests.", flush=True)
print("some absl log", file=sys.stderr, flush=True)
if "FAIL" in args.text:
    print("Traceback: boom", file=sys.stderr)
    sys.exit(3)
open(args.output_path, "wb").write(b"RIFF")
n = len(args.text)
m = {"rtf": n / 10, "first_pcm_seconds": n / 100, "registration_seconds": 0.05,
     "synthesis_seconds": n / 10 * 2.0, "audio_seconds": 2.0, "frames": 25,
     "stop_reason": "text_budget_50_max_stop_p0.100" if "NOSTOP" in args.text else "stop_at_25_p0.900",
     "seed": int(args.seed), "max_decode_length": args.max_decode_length}
print("[infer_qwtts_rvq] STREAM_COMPLETE " + json.dumps(m, ensure_ascii=False), flush=True)
print("[infer_qwtts_rvq] STREAM_SUMMARY {}", flush=True)
"""


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / "fake_infer.py"
    script.write_text(_FAKE, encoding="utf-8")
    monkeypatch.setitem(ob._SCRIPTS, "onnx", str(script))
    monkeypatch.setitem(ob._SCRIPTS, "cuda", str(script))
    return script


def _run(text: str, tmp_path: Path, **kw) -> dict:
    return ob.run_official(
        "onnx",
        hf_model=tmp_path / "pkg",
        text=text,
        reference_audio=tmp_path / "ref.wav",
        output_path=tmp_path / "out.wav",
        log_path=tmp_path / "logs" / "x.log",
        **kw,
    )


# ---------------------------------------------------------------------------
# parse_stream_complete
# ---------------------------------------------------------------------------


def test_parse_stream_complete_takes_last_line() -> None:
    log = (
        '[infer_qwtts_rvq] STREAM_COMPLETE {"rtf": 1.0}\n'
        "noise\n"
        '[infer_qwtts_rvq] STREAM_COMPLETE {"rtf": 0.25, "stop_reason": "stop_at_3_p0.5"}\n'
        '[infer_qwtts_rvq] STREAM_SUMMARY {"x": 1}\n'
    )
    assert ob.parse_stream_complete(log) == {"rtf": 0.25, "stop_reason": "stop_at_3_p0.5"}


def test_parse_stream_complete_missing_or_broken() -> None:
    assert ob.parse_stream_complete("") is None
    assert ob.parse_stream_complete("STREAM_SUMMARY {}\n") is None
    assert ob.parse_stream_complete('[x] STREAM_COMPLETE {"rtf": 0.2\n') is None
    assert ob.parse_stream_complete("[x] STREAM_COMPLETE [1, 2]\n") is None


# ---------------------------------------------------------------------------
# run_official
# ---------------------------------------------------------------------------


def test_run_official_success(fake: Path, tmp_path: Path) -> None:
    row = _run("こんにちは", tmp_path, seed=7, extra_args=["--max_decode_length", "500"])
    assert row["rc"] == 0 and row["error"] is None
    assert row["rtf"] == pytest.approx(0.5)
    assert row["first_pcm_ms"] == pytest.approx(50.0)
    assert row["registration_ms"] == pytest.approx(50.0)
    assert row["synthesis_s"] == pytest.approx(1.0)
    assert row["audio_s"] == pytest.approx(2.0)
    assert row["frames"] == 25
    assert row["stop_reason"] == "stop_at_25_p0.900"
    assert row["wall_s"] > 0
    log = Path(row["log"]).read_text(encoding="utf-8")
    assert "STREAM_COMPLETE" in log and "some absl log" in log
    assert "--seed 7" in log and "--max_decode_length 500" in log and "--perf_log" in log
    assert (tmp_path / "out.wav").is_file()


def test_run_official_failure(fake: Path, tmp_path: Path) -> None:
    row = _run("FAIL please", tmp_path)
    assert row["rc"] == 3
    assert row["error"] and "rc=3" in row["error"] and "boom" in row["error"]
    for key in ("rtf", "first_pcm_ms", "registration_ms", "synthesis_s", "audio_s", "frames"):
        assert row[key] is None
    assert Path(row["log"]).is_file()


def test_run_official_accepts_existing_path(fake: Path, tmp_path: Path) -> None:
    row = ob.run_official(
        str(fake),
        hf_model="pkg",
        text="abc",
        reference_audio="ref.wav",
        output_path=tmp_path / "o.wav",
    )
    assert row["error"] is None and row["log"] is None
    with pytest.raises(ValueError):
        ob.run_official(
            "nope", hf_model="p", text="a", reference_audio="r", output_path=tmp_path / "o.wav"
        )


def test_run_official_default_scripts_are_official() -> None:
    root = REPO
    assert ob._resolve_script("cuda", root) == root / "infer.py"
    assert ob._resolve_script("onnx", root) == root / "onnx" / "infer.py"


# ---------------------------------------------------------------------------
# bench_texts
# ---------------------------------------------------------------------------


def _eval_set(path: Path) -> Path:
    items = []
    for cat in ("normal", "number", "short"):
        for i in range(3):
            synth = None if (cat == "number" and i == 0) else f"D-{cat}-{i}"
            items.append(
                EvalItem(id=f"{cat}-{i:03d}", text=f"T-{cat}-{i}", category=cat, synth_text=synth)
            )
    save_eval_set(EvalSet(name="tiny", version="1", items=tuple(items)), path)
    return path


def test_bench_texts_per_category_and_deterministic(tmp_path: Path) -> None:
    path = _eval_set(tmp_path / "set.json")
    got = ob.bench_texts(path, per_category=2)
    assert got == [
        ("normal-000", "D-normal-0"),
        ("normal-001", "D-normal-1"),
        ("number-000", "T-number-0"),  # synth_text が無い -> text
        ("number-001", "D-number-1"),
        ("short-000", "D-short-0"),
        ("short-001", "D-short-1"),
    ]
    assert ob.bench_texts(path, per_category=2) == got
    sub = ob.bench_texts(path, per_category=1, categories=["short", "normal"], field="text")
    assert sub == [("short-000", "T-short-0"), ("normal-000", "T-normal-0")]


def test_bench_texts_real_eval_set_has_12() -> None:
    path = REPO / "data" / "eval" / "hojo_ja_cat_v1_D.json"
    if not path.is_file():
        pytest.skip("eval set not present")
    got = ob.bench_texts(path)
    assert len(got) == 12 and len({tid for tid, _ in got}) == 12


# ---------------------------------------------------------------------------
# run_bench
# ---------------------------------------------------------------------------


def _bench(tmp_path: Path, texts, **kw) -> dict:
    return ob.run_bench(
        "onnx",
        hf_model=tmp_path / "pkg",
        texts=texts,
        reference_audio=tmp_path / "ref.wav",
        out_dir=tmp_path / "out",
        system={"name": "j1"},
        env={"OMP_NUM_THREADS": "3"},
        **kw,
    )


def test_run_bench_rows_and_summary(fake: Path, tmp_path: Path) -> None:
    texts = [("a", "x" * 2), ("b", "x" * 4), ("c", "NOSTOP"), ("d", "FAIL")]
    summary = _bench(tmp_path, texts)
    out = tmp_path / "out"
    rows = [json.loads(ln) for ln in (out / "rows.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["a", "b", "c", "d"]
    for r in rows:
        assert {"id", "text", "rc", "wall_s", "rtf", "first_pcm_ms", "registration_ms"} <= set(r)
        assert {"synthesis_s", "audio_s", "frames", "stop_reason", "log", "error"} <= set(r)
    assert (out / "audio" / "a.wav").is_file() and (out / "logs" / "d.log").is_file()

    on_disk = json.loads((out / "summary.json").read_text())
    assert on_disk == summary
    assert summary["task"] == "speed_onnx" and summary["script"] == "onnx/infer.py"
    assert summary["system"] == {"name": "j1"}
    assert summary["n"] == 4 and summary["n_ok"] == 3
    rtf = [0.2, 0.4, 0.6]
    assert summary["rtf_p50"] == pytest.approx(0.4)
    assert summary["rtf_mean"] == pytest.approx(np.mean(rtf))
    assert summary["rtf_p95"] == pytest.approx(np.percentile(rtf, 95))
    assert summary["first_pcm_ms_p50"] == pytest.approx(40.0)
    assert summary["registration_ms_p50"] == pytest.approx(50.0)
    assert summary["audio_s_total"] == pytest.approx(6.0)
    assert summary["n_hit_max"] == 1
    assert summary["env"] == {"OMP_NUM_THREADS": "3", "ORT_INTRA_OP_THREADS": "3"}
    assert set(summary["host"]) == {"platform", "machine", "processor", "cpu_count", "gpu"}
    for key in (
        "hf_model",
        "reference_audio",
        "first_pcm_ms_mean",
        "first_pcm_ms_p95",
        "created_at",
    ):
        assert key in summary
    assert summary["created_at"].endswith("+00:00")


def test_run_bench_resumes_and_skips_done_ids(
    fake: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bench(tmp_path, [("a", "xx")])
    calls: list[str] = []
    real = ob.run_official

    def spy(*args, **kw):
        calls.append(kw["text"])
        return real(*args, **kw)

    monkeypatch.setattr(ob, "run_official", spy)
    summary = _bench(tmp_path, [("a", "xx"), ("b", "xxxx")], keep_audio=False)
    assert calls == ["xxxx"]
    rows = (tmp_path / "out" / "rows.jsonl").read_text().splitlines()
    assert len(rows) == 2
    assert summary["n"] == 2 and summary["rtf_p50"] == pytest.approx(0.3)
    assert not (tmp_path / "out" / "audio" / "b.wav").exists()
    assert (tmp_path / "out" / "audio" / "a.wav").exists()


def test_run_bench_rejects_bad_script_and_dup_ids(fake: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _bench(tmp_path, [("a", "x"), ("a", "y")])
    with pytest.raises(ValueError):
        ob.run_bench(
            "tpu",
            hf_model="p",
            texts=[("a", "x")],
            reference_audio="r",
            out_dir=tmp_path / "o",
            system={},
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_parser() -> None:
    args = ob.build_parser().parse_args(
        [
            "--script",
            "cuda",
            "--hf-model",
            "P",
            "--system-name",
            "j1",
            "--reference-audio",
            "R",
            "--out",
            "O",
            "--text",
            "en2=Lions hunt, = prey.",
            "--text",
            "x=y",
            "--categories",
            "normal",
            "long",
            "--extra-arg=--max_decode_length",
            "--extra-arg",
            "500",
        ]
    )
    assert args.script == "cuda" and args.per_category == 2 and args.field == "synth_text"
    assert args.texts == [("en2", "Lions hunt, = prey."), ("x", "y")]
    assert args.categories == ["normal", "long"]
    assert args.extra_args == ["--max_decode_length", "500"]
    assert args.seed == 42 and args.keep_audio is True and args.texts_from is None
    with pytest.raises(SystemExit):
        ob.build_parser().parse_args(["--script", "onnx", "--text", "noequals"])
    with pytest.raises(SystemExit):
        ob.build_parser().parse_args(
            ["--script", "gpu", "--hf-model", "P", "--system-name", "s"]
            + ["--reference-audio", "R", "--out", "O"]
        )


def test_cli_main_end_to_end(fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    set_path = _eval_set(tmp_path / "set.json")
    rc = ob.main(
        [
            "--script",
            "onnx",
            "--hf-model",
            str(tmp_path / "pkg"),
            "--system-name",
            "public",
            "--reference-audio",
            str(tmp_path / "ref.wav"),
            "--out",
            str(tmp_path / "o"),
            "--texts-from",
            str(set_path),
            "--per-category",
            "1",
            "--text",
            "en2=Lions hunt their prey.",
            "--texts-label",
            "ja_D",
        ]
    )
    assert rc == 0
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert summary["n"] == 4 and summary["n_ok"] == 4
    assert summary["system"] == {
        "name": "public",
        "package": str(tmp_path / "pkg"),
        "texts": "ja_D",
    }
    ids = [json.loads(ln)["id"] for ln in (tmp_path / "o" / "rows.jsonl").read_text().splitlines()]
    assert ids == ["normal-000", "number-000", "short-000", "en2"]
    assert (
        ob.main(
            ["--script", "onnx", "--hf-model", "P", "--system-name", "s"]
            + ["--reference-audio", "R", "--out", str(tmp_path / "e")]
        )
        == 2
    )
    capsys.readouterr()


def test_module_runs_as_script() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "hojo_jp.eval.official_bench", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0 and "--texts-from" in out.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_mac_script_syntax() -> None:
    script = REPO / "scripts" / "j1_final_eval_mac.sh"
    out = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
