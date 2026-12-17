"""J1 最終評価のまとめ役（hojo_jp.eval.final）: 重いモデルを使わずに確かめる。"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from hojo_jp.eval import final
from hojo_jp.eval.audio import save_audio
from hojo_jp.eval.manifest import EvalItem, EvalSet, save_eval_set

SR = 24000


def _tone(seconds: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# --------------------------------------------------------------------------- fakes


class FakeSynth:
    """文字数に比例した長さの正弦波。``last_metrics`` に停止理由を残す（「止」を含む文は失敗）。"""

    sample_rate = SR

    def __init__(self, **options: Any) -> None:
        self.options = options
        self.chunking: Any = None
        self.last_metrics: dict[str, Any] = {}
        self.calls: list[tuple[str, str | None]] = []

    def __call__(
        self,
        text: str,
        *,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        self.calls.append((text, reference_audio))
        failed = "止" in text
        self.last_metrics = {
            "stop_reason": "text_budget_10_max_stop_p0.100" if failed else "stop_at_10_p0.900",
            "frames": 10,
        }
        if self.chunking is not None:
            self.last_metrics.update(n_chunks=2, chunk_stop_fail=int(failed))
        return _tone(0.05 * len(text) + 0.2)


class FakeEmbedder:
    """音声の平均振幅と長さから作る 2 次元の埋め込み（同じ長さの音声は同じ向き）。"""

    name = "fake"
    sample_rate = 16000

    def embed(self, wav: np.ndarray, sr: int) -> np.ndarray:
        return np.array([1.0, len(wav) / sr], dtype=np.float32)


@pytest.fixture()
def fake_synth_module(monkeypatch: pytest.MonkeyPatch) -> list[FakeSynth]:
    made: list[FakeSynth] = []

    def create(**options: Any) -> FakeSynth:
        s = FakeSynth(**options)
        made.append(s)
        return s

    mod = types.ModuleType("_final_fake_synth")
    mod.create = create  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_final_fake_synth", mod)
    return made


def _eval_set(path: Path) -> Path:
    items = (
        EvalItem(id="n-000", text="今日は良い天気です。", synth_text="キョーワ", category="normal"),
        EvalItem(id="n-001", text="止まらない文です。", synth_text="止まらない", category="normal"),
        EvalItem(id="l-000", text="長い文を読みます。", synth_text="ナガイ", category="long"),
    )
    save_eval_set(EvalSet(name="tiny", version="1", items=items), path)
    return path


def _suite_cfg(tmp_path: Path, **tasks: Any) -> dict[str, Any]:
    ref = tmp_path / "ref.wav"
    save_audio(ref, _tone(1.0), SR)
    return {
        "seed": 42,
        "reference_audio": str(ref),
        "data_dir": str(tmp_path / "data"),
        "reading_converter": None,
        "systems": {
            "j1": {"package": str(tmp_path / "pkg_j1"), "frontend": "D"},
            "base_ext": {"package": str(tmp_path / "pkg_base"), "frontend": "D"},
        },
        "synth": {"spec": "_final_fake_synth:create", "options": {"device": "cpu"}},
        "asr": {
            "ja": {"backend": "mock", "fn": None, "mapping": {"n-000": "今日は良い天気です。"}}
        },
        "sim": [],
        "tasks": tasks,
    }


# --------------------------------------------------------------------------- config


def test_load_suite_expands_env_and_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PKG", "/x/pkg")
    path = tmp_path / "s.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "reference_audio": "$REF_UNSET",
                "systems": {"j1": {"package": "${PKG}/a"}},
                "tasks": {"reading": {"systems": ["j1"]}},
            }
        ),
        encoding="utf-8",
    )
    cfg = final.load_suite(path)
    assert cfg["systems"]["j1"]["package"] == "/x/pkg/a"
    assert final._unexpanded(cfg) == ["reference_audio: $REF_UNSET"]

    path.write_text(yaml.safe_dump({"systems": {"j1": {"package": "p"}}, "tasks": {"nope": {}}}))
    with pytest.raises(ValueError, match="unknown task"):
        final.load_suite(path)
    path.write_text(
        yaml.safe_dump(
            {"systems": {"j1": {"package": "p"}}, "tasks": {"reading": {"systems": ["x"]}}}
        )
    )
    with pytest.raises(ValueError, match="unknown system"):
        final.load_suite(path)
    path.write_text(yaml.safe_dump({"systems": {"gt": {"package": "p"}}, "tasks": {"reading": {}}}))
    with pytest.raises(ValueError, match="reserved"):
        final.load_suite(path)


def test_repo_config_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("PKG", "BASE_PKG", "PUB_PKG", "DATA_DIR", "REF"):
        monkeypatch.setenv(var, f"/w/{var.lower()}")
    root = Path(__file__).resolve().parents[2]
    cfg = final.load_suite(root / "configs/eval/suites/j1_final.yaml")
    assert set(cfg["tasks"]) <= set(final.TASK_ORDER)
    assert cfg["systems"]["j1"]["package"] == "/w/pkg"
    required = {k: v for k, v in cfg.items() if k != "sim"}
    assert final._unexpanded(required) == []
    # 参照の雑音除去（EXP-009）: J1 と同じ重みで FLEURS を回す。既存の system の並びは変えない
    dn = cfg["systems"]["j1_dn"]
    assert dn["package"] == cfg["systems"]["j1"]["package"]
    assert dn["frontend"] == cfg["systems"]["j1"]["frontend"]
    assert dn["options"] == {"ref_denoise": True}
    assert cfg["tasks"]["zeroshot_fleurs"]["systems"] == ["j1", "base_ext", "j1_dn"]
    assert "options" not in cfg["systems"]["j1"]


def test_stop_failed_matches_training_definition() -> None:
    assert not final.stop_failed("stop_at_12_p0.812")
    assert final.stop_failed("text_budget_40_max_stop_p0.120")
    assert final.stop_failed("max_seq_len")


# --------------------------------------------------------------------------- SIM


def test_score_sim_rows_summary_and_errors(tmp_path: Path) -> None:
    a, b, ref = tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "r.wav"
    save_audio(a, _tone(1.0), SR)
    save_audio(b, _tone(2.0), SR)
    save_audio(ref, _tone(1.0), SR)
    pairs = [
        ("a", str(a), str(ref)),
        ("b", str(b), str(ref)),
        ("c", str(tmp_path / "no.wav"), str(ref)),
    ]
    rows, summary = final.score_sim(pairs, {"fake": FakeEmbedder()})
    by_id = {r["id"]: r for r in rows}
    assert by_id["a"]["sim_fake"] == pytest.approx(1.0)
    assert 0.0 < by_id["b"]["sim_fake"] < 1.0
    assert by_id["c"]["sim_fake"] is None and "sim_fake_error" in by_id["c"]
    assert summary["fake"]["n"] == 2 and summary["fake"]["n_failed"] == 1
    lo, hi = summary["fake"]["ci95"]
    assert lo <= summary["fake"]["mean"] <= hi


def test_load_embedders_skips_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    from hojo_jp.eval import speaker

    def broken(**_: Any) -> Any:
        raise FileNotFoundError("no checkpoint")

    monkeypatch.setitem(speaker._REGISTRY, "_ok", lambda **_: FakeEmbedder())
    monkeypatch.setitem(speaker._REGISTRY, "_broken", broken)
    got = final.load_embedders(
        [{"name": "_ok", "label": "main"}, {"name": "_broken", "optional": True}], lambda _m: None
    )
    assert list(got) == ["main"]
    with pytest.raises(FileNotFoundError):
        final.load_embedders([{"name": "_broken"}], lambda _m: None)
    with pytest.raises(RuntimeError, match="no speaker model"):
        final.load_embedders([{"name": "_broken", "optional": True}], lambda _m: None)


# --------------------------------------------------------------------------- run


def test_run_suite_reading_resume_and_summary(
    tmp_path: Path, fake_synth_module: list[FakeSynth]
) -> None:
    es = _eval_set(tmp_path / "set.json")
    cfg = _suite_cfg(
        tmp_path,
        reading={"systems": ["j1", "base_ext"], "eval_set": str(es), "chunk_max_chars": [40]},
    )
    cfg["systems"]["j1"]["reading_chunks"] = [40, 0]
    out = tmp_path / "out"
    res = final.run_suite(cfg, out, log=lambda _m: None)
    assert res["errors"] == []
    assert (out / "reading/j1/chunk40/report.json").is_file()
    assert (out / "reading/j1/nochunk/report.json").is_file()
    assert (out / "reading/base_ext/chunk40/report.json").is_file()
    # 1 system 1 回だけ読む
    assert len(fake_synth_module) == 2
    assert fake_synth_module[0].options["model_dir"] == str(tmp_path / "pkg_j1")
    # 停止の失敗は stop_reason から（3 文中 1 文）
    rows = {(r["system"], r["variant"]): r for r in res["results"]}
    assert rows[("j1", "chunk40")]["stop_fail_rate"] == pytest.approx(1 / 3)
    assert rows[("j1", "chunk40")]["chunk_stop_fail_rate"] == pytest.approx(1 / 6)
    assert rows[("j1", "nochunk")]["chunk_stop_fail_rate"] is None
    assert rows[("j1", "chunk40")]["n"] == 3
    rep = json.loads((out / "reading/j1/chunk40/report.json").read_text())
    assert rep["rows"][0]["stop_reason"].startswith("stop_at")
    assert rep["meta"]["system"]["chunk_max_chars"] == 40
    # 対応ありの比較（j1 - base_ext、id で対応）
    cmps = [c for c in res["comparisons"] if c["task"] == "reading" and c["metric"] == "cer"]
    assert cmps and cmps[0]["n"] == 3 and cmps[0]["a"] == "base_ext"
    md = (out / "summary.md").read_text()
    assert "読み CER" in md and "対応ありの比較" in md
    assert (out / "results.jsonl").is_file() and (out / "meta.json").is_file()

    # もう一度回すと終わった項目を飛ばす
    n_before = len(fake_synth_module)
    final.run_suite(cfg, out, log=lambda _m: None)
    assert len(fake_synth_module) == n_before
    final.run_suite(cfg, out, force=True, log=lambda _m: None)
    assert len(fake_synth_module) == n_before + 2


def test_system_options_reach_the_factory_and_the_report(
    tmp_path: Path, fake_synth_module: list[FakeSynth]
) -> None:
    es = _eval_set(tmp_path / "set.json")
    cfg = _suite_cfg(
        tmp_path,
        reading={"systems": ["j1", "j1_dn"], "eval_set": str(es), "chunk_max_chars": [40]},
    )
    cfg["systems"]["j1_dn"] = {
        "package": str(tmp_path / "pkg_j1"),
        "frontend": "D",
        "options": {"ref_denoise": True},
    }
    out = tmp_path / "out"
    res = final.run_suite(cfg, out, log=lambda _m: None)
    assert res["errors"] == []
    by_pkg = [(s.options.get("ref_denoise"), s.options["device"]) for s in fake_synth_module]
    assert by_pkg == [(None, "cpu"), (True, "cpu")]  # synth.options に system の options を重ねる
    rep = json.loads((out / "reading/j1_dn/chunk40/report.json").read_text())
    assert rep["meta"]["system"]["options"] == {"ref_denoise": True}
    rep_j1 = json.loads((out / "reading/j1/chunk40/report.json").read_text())
    assert "options" not in rep_j1["meta"]["system"]


def test_run_suite_records_task_errors(tmp_path: Path, fake_synth_module: list[FakeSynth]) -> None:
    cfg = _suite_cfg(
        tmp_path, reading={"systems": ["j1"], "eval_set": str(tmp_path / "missing.json")}
    )
    res = final.run_suite(cfg, tmp_path / "out", log=lambda _m: None)
    assert res["errors"] and res["errors"][0]["task"] == "reading"
    assert (tmp_path / "out/errors.jsonl").is_file()
    assert "失敗した項目" in (tmp_path / "out/summary.md").read_text()


def test_run_suite_rejects_unset_env(tmp_path: Path) -> None:
    cfg = _suite_cfg(tmp_path, reading={"systems": ["j1"]})
    cfg["systems"]["j1"]["package"] = "$NOT_SET_ANYWHERE"
    with pytest.raises(ValueError, match="unset environment"):
        final.run_suite(cfg, tmp_path / "out", log=lambda _m: None)


def test_run_suite_zeroshot_with_gt_and_sim(
    tmp_path: Path, fake_synth_module: list[FakeSynth], monkeypatch: pytest.MonkeyPatch
) -> None:
    from hojo_jp.eval.sets import zeroshot

    built: dict[str, Any] = {}

    def fake_build(data_dir: str, out_dir: Path, **kw: Any) -> Path:
        built.update(kw, data_dir=data_dir)
        out_dir = Path(out_dir)
        items = []
        for i in range(3):
            iid = f"fleurs_ja-{i:04d}"
            save_audio(out_dir / f"audio/target/{iid}.wav", _tone(1.0 + i), SR)
            save_audio(out_dir / f"audio/ref/{iid}.wav", _tone(1.0), SR)
            items.append(
                EvalItem(
                    id=iid,
                    text="今日は良い天気です。",
                    synth_text="キョーワ",
                    subset="fleurs_ja",
                    reference_audio=f"audio/ref/{iid}.wav",
                    target_audio=f"audio/target/{iid}.wav",
                    meta={"frontend_id": "D"},
                )
            )
        path = out_dir / "eval_set.json"
        save_eval_set(EvalSet(name="zs", version="1", items=tuple(items)), path)
        return path

    monkeypatch.setattr(zeroshot, "build", fake_build)
    monkeypatch.setattr(final, "load_embedders", lambda specs, log: {"fake": FakeEmbedder()})
    cfg = _suite_cfg(
        tmp_path,
        zeroshot_fleurs={
            "systems": ["j1", "base_ext"],
            "source": "fleurs_ja",
            "chunk_max_chars": 40,
            "gt": True,
            "device": "cpu",
            "select": {"max_items": 50, "speaker_mode": "embedding"},
        },
    )
    out = tmp_path / "out"
    res = final.run_suite(cfg, out, limit=2, log=lambda _m: None)
    assert res["errors"] == []
    assert built["source"] == "fleurs_ja" and built["max_items"] == 2
    assert built["vae_package"] == str(tmp_path / "pkg_j1")
    for label in ("gt", "j1", "base_ext"):
        assert (out / f"zeroshot_fleurs/{label}/report.json").is_file()
        assert (out / f"zeroshot_fleurs/{label}/sim_summary.json").is_file()
    # 参照は項目ごとの参照音声
    refs = {r for _, r in fake_synth_module[0].calls}
    assert all(r and "/audio/ref/" in r for r in refs)
    gt_sim = [
        json.loads(x) for x in (out / "zeroshot_fleurs/gt/sim.jsonl").read_text().splitlines()
    ]
    assert gt_sim[0]["sim_fake"] == pytest.approx(1.0)  # 長さ 1 秒どうし
    rows = {(r["task"], r["system"]): r for r in res["results"]}
    assert rows[("zeroshot_fleurs", "j1")]["sim"]["fake"]["n"] == 3
    assert any(c["metric"] == "sim_fake" for c in res["comparisons"])
    assert "zero-shot" in (out / "summary.md").read_text()


def test_summarize_reads_speed_and_en_zh(tmp_path: Path) -> None:
    out = tmp_path / "res"
    speed = {
        "task": "speed_onnx",
        "system": {"name": "j1"},
        "n": 2,
        "n_ok": 2,
        "rtf_p50": 0.2,
        "rtf_p95": 0.25,
        "rtf_mean": 0.21,
        "first_pcm_ms_p50": 66.0,
        "first_pcm_ms_p95": 70.0,
        "registration_ms_p50": 300.0,
        "n_hit_max": 0,
    }
    (out / "mac/speed_onnx/j1").mkdir(parents=True)
    (out / "mac/speed_onnx/j1/summary.json").write_text(json.dumps(speed))
    (out / "speed_cuda/j1/ja_D").mkdir(parents=True)
    (out / "speed_cuda/j1/ja_D/summary.json").write_text(
        json.dumps({**speed, "task": "speed_cuda"})
    )
    for system, err in (("public", 0.05), ("j1", 0.10)):
        d = out / "en_zh" / system
        d.mkdir(parents=True)
        summ = {
            "task": "en_zh",
            "by_lang": {
                "en": {
                    "metric": "wer",
                    "n": 2,
                    "n_failed": 0,
                    "mean": err,
                    "ci95": [0, 1],
                    "micro": err,
                }
            },
        }
        (d / "summary.json").write_text(json.dumps(summ))
        rows = [
            {"id": "en-001", "lang": "en", "err": err, "status": "ok"},
            {"id": "en-002", "lang": "en", "err": err * 2, "status": "ok"},
        ]
        (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = final.summarize(out)
    tasks = sorted(r["task"] for r in res["results"])
    assert tasks == ["en_zh", "en_zh", "speed_cuda", "speed_onnx"]
    speed_rows = [r for r in res["results"] if r["task"] == "speed_onnx"]
    assert speed_rows[0]["variant"] == "mac/speed_onnx/j1" and speed_rows[0]["rtf_p50"] == 0.2
    md = res["summary_md"]
    assert "CPU onnx/infer.py" in md and "CUDA infer.py" in md and "英語・中国語" in md
    assert any(c["task"] == "en_zh" for c in res["comparisons"])


def test_cli_summarize(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "r").mkdir()
    assert final.main(["summarize", str(tmp_path / "r")]) == 0
    assert "J1 最終評価" in capsys.readouterr().out
