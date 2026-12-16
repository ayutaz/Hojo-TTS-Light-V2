"""scripts/vast_jobs/p2_gol_ingest.py: per-game append, resume, prefetch limits, cleanup.

Runs the real pipeline (light stages only) over tiny gol-like tars; the download is
replaced by a local copy, so nothing touches the network.
"""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import tarfile
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

from hojo_jp.data.pipeline.writer import read_jsonl
from hojo_jp.data.sources.gol import build_ingest_plan

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "vast_jobs" / "p2_gol_ingest.py"


@pytest.fixture(scope="module")
def drv() -> ModuleType:
    spec = importlib.util.spec_from_file_location("p2_gol_ingest", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wav(seconds: float, f0: float) -> bytes:
    buf = io.BytesIO()
    t = np.arange(int(16000 * seconds)) / 16000
    sf.write(buf, (0.2 * np.sin(2 * np.pi * f0 * t)).astype(np.float32), 16000, format="WAV")
    return buf.getvalue()


GAMES = {
    "A" * 32: {"1" * 32: [1.5] * 5, "2" * 32: [1.2] * 4},
    "B" * 32: {"3" * 32: [1.4] * 6},
    "C" * 32: {"4" * 32: [1.3] * 4, "5" * 32: [1.1] * 3},
}


def _tar_bytes(speakers: dict[str, list[float]]) -> bytes:
    index, files = [], {}
    for k, (spk, durs) in enumerate(speakers.items()):
        for i, d in enumerate(durs):
            name = f"{i:04d}.wav"
            files[f"{spk}/{name}"] = _wav(d, 150 + 40 * k)
            index.append({"Speaker": spk, "Text": "こんにちは", "FilePath": name, "Duration": d})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, payload in [("index.json", json.dumps(index).encode()), *files.items()]:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


@pytest.fixture()
def env(tmp_path: Path) -> dict[str, Any]:
    store = tmp_path / "hub"
    store.mkdir()
    sizes = {}
    groups = {}
    for game, speakers in GAMES.items():
        blob = _tar_bytes(speakers)
        (store / f"{game}.tar").write_bytes(blob)
        sizes[f"{game}.tar"] = len(blob)
        for spk, durs in speakers.items():
            groups[(game, spk)] = [(f"{spk}/{i:04d}.wav", d) for i, d in enumerate(durs)]
    plan = build_ingest_plan(
        groups,
        sizes,
        num_machines=1,
        target_input_hours=1.0,
        min_speaker_seconds=4.0,
        max_seconds_per_speaker=5.0,
        num_heldout=0,
        shard_size=2,
        shard_stride=10,
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    cfg = {
        "name": "t",
        "output_dir": str(tmp_path / "unused"),
        "source": {"kind": "source", "target": "x:y", "kwargs": {"accounting": {}}},
        "shard_size": 2,
        "batch_size": 2,
        "stages": {
            "resample": {"target_sample_rate": 24000},
            "trim": {"method": "energy"},
            "length": {"min_sec": 1.0, "max_sec": 20.0},
        },
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    common = [
        "--plan",
        str(plan_path),
        "--out",
        str(tmp_path / "out"),
        "--tar-root",
        str(tmp_path / "tars"),
        "--machine-index",
        "0",
        "--num-workers",
        "2",
        "--poll",
        "0.02",
    ]
    return {"plan": plan, "store": store, "common": common, "cfg": cfg_path, "tmp": tmp_path}


def _fake_download(drv: ModuleType, store: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def download(game: dict[str, Any], layout: Any, revision: str | None) -> None:
        calls.append(game["game_id"])
        target = layout.tar_dir(game["game_id"])
        target.mkdir(parents=True, exist_ok=True)
        for tar in game["tars"]:
            shutil.copy(store / tar, target / tar)

    monkeypatch.setattr(drv, "download_game", download)
    return calls


def _work(drv: ModuleType, env: dict[str, Any], worker: int) -> int:
    threads = str(torch.get_num_threads())
    return drv.main(
        ["work", *env["common"], "--config", str(env["cfg"]), "--worker-index", str(worker)]
        + ["--num-threads", threads]
    )


def test_fetch_work_resume_cleanup_finalize(
    drv: ModuleType, env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _fake_download(drv, env["store"], monkeypatch)
    fetch = threading.Thread(
        target=drv.main, args=(["fetch", *env["common"], "--prefetch", "5", "--min-free-gb", "0"],)
    )
    fetch.start()
    assert _work(drv, env, 0) == 0
    assert _work(drv, env, 1) == 0
    fetch.join(timeout=30)
    assert not fetch.is_alive()
    plan = env["plan"]
    out = env["tmp"] / "out"
    layout = drv.Layout(out, env["tmp"] / "tars", 2)
    games = [g["game_id"] for g in plan["games"]]
    assert sorted(calls) == sorted(games)
    assert all(layout.complete(g) for g in games)
    assert not any(layout.tar_dir(g).exists() for g in games)  # tars deleted

    # every selected utterance went through exactly once, in its game's shard range
    seen: dict[str, int] = {}
    for p in sorted((out / "records").glob("shard-*.jsonl")):
        shard = int(p.name[6:11])
        for row in read_jsonl(p):
            game = row["utterance_id"].split(":")[1]
            base = next(g["shard_base"] for g in plan["games"] if g["game_id"] == game)
            assert base <= shard < base + 10
            seen[row["utterance_id"]] = seen.get(row["utterance_id"], 0) + 1
    assert set(seen.values()) == {1}
    assert len(seen) == plan["totals"]["selected_count"]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config"]["source"]["plan_id"] == plan["plan_id"]
    assert sorted(manifest["source_shards"]) == sorted(games)
    marker = json.loads(layout.worker_done(games[0], 0).read_text())
    assert marker["accounting"]["ok"] and marker["error"] is None

    # resume: nothing left to do, no shard rewritten
    stamps = {p: p.stat().st_mtime_ns for p in (out / "shards").glob("*.json")}
    assert _work(drv, env, 0) == 0
    assert {p: p.stat().st_mtime_ns for p in (out / "shards").glob("*.json")} == stamps

    assert drv.main(["status", *env["common"]]) == 0
    status = json.loads((out / "logs" / "progress.jsonl").read_text().splitlines()[-1])
    assert status["games_done"] == status["games_total"] == len(games)
    assert drv.main(["finalize", *env["common"], "--config", str(env["cfg"])]) == 0
    machine = json.loads((out / "stats" / "machine.json").read_text())
    assert set(machine["per_game"]) == set(games)
    summary = json.loads((out / "stats" / "summary.json").read_text())
    assert summary["n_input"] == len(seen)


def test_worker_skips_a_game_whose_download_failed(
    drv: ModuleType, env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_download(drv, env["store"], monkeypatch)
    plan = env["plan"]
    layout = drv.Layout(env["tmp"] / "out", env["tmp"] / "tars", 2)
    bad = plan["games"][1]["game_id"]
    drv.write_json(layout.failed(bad), {"game": bad, "error": "boom"})
    for g in plan["games"]:
        if g["game_id"] != bad:
            assert drv.fetch_one(g, layout, None, 1)
    assert _work(drv, env, 0) == 0
    assert not layout.worker_done(bad, 0).exists()
    assert drv.cleanup_finished(plan["games"], layout) == []  # worker 1 has not run yet


def test_fetch_one_marks_failed_after_retries(
    drv: ModuleType, env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(game: Any, layout: Any, revision: Any) -> None:
        layout.tar_dir(game["game_id"]).mkdir(parents=True, exist_ok=True)
        raise OSError("connection reset")

    monkeypatch.setattr(drv, "download_game", broken)
    monkeypatch.setattr(drv.time, "sleep", lambda s: None)
    layout = drv.Layout(env["tmp"] / "out", env["tmp"] / "tars", 2)
    game = env["plan"]["games"][0]
    assert not drv.fetch_one(game, layout, None, 2)
    failed = json.loads(layout.failed(game["game_id"]).read_text())
    assert "connection reset" in failed["error"]
    assert not layout.tar_dir(game["game_id"]).exists()


def test_room_for(drv: ModuleType) -> None:
    g = {"tar_bytes": 10}
    big = {"tar_bytes": 100}
    kw = dict(prefetch=2, max_tar_bytes=50, free_bytes=1000, min_free_bytes=100)
    assert drv.room_for(big, [], [], **kw)  # nothing on disk: always
    assert drv.room_for(g, [g], [g], **kw)
    assert not drv.room_for(g, [g, g], [g], **kw)  # prefetch
    assert not drv.room_for(g, [{"tar_bytes": 45}], [], **kw)  # bytes cap
    kw_low = dict(kw, free_bytes=115)
    assert not drv.room_for(g, [g], [g], **kw_low)  # free space after running downloads
    assert drv.room_for(g, [g], [], **kw_low)


def test_wait_ready_raises_when_fetcher_is_gone(drv: ModuleType, tmp_path: Path) -> None:
    layout = drv.Layout(tmp_path / "out", tmp_path / "tars", 1)
    with pytest.raises(RuntimeError, match="fetcher"):
        drv.wait_ready(layout, "G", 0.0, fetch_alive=lambda: False)
    drv.write_json(layout.ready("G"), {})
    assert drv.wait_ready(layout, "G", 0.0)
    t0 = time.time()
    drv.write_json(layout.failed("H"), {})
    assert not drv.wait_ready(layout, "H", 0.0) and time.time() - t0 < 1
