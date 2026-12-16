"""Runner: append shards to an existing output_dir (one source shard / game at a time)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hojo_jp.data.pipeline.cli import main
from hojo_jp.data.pipeline.config import PipelineConfig, config_sha256
from hojo_jp.data.pipeline.inputs import iter_source
from hojo_jp.data.pipeline.runner import build_stages, run
from hojo_jp.data.pipeline.writer import read_jsonl


def _cfg(tmp_path: Path, count: int = 5) -> tuple[PipelineConfig, dict[str, Any]]:
    raw: dict[str, Any] = {
        "name": "t",
        "output_dir": str(tmp_path / "out"),
        "source": {"kind": "synthetic", "count": count, "seconds": 1.5},
        "shard_size": 2,
        "batch_size": 2,
        "stages": {"resample": {"target_sample_rate": 24000}, "length": {"min_sec": 1.0}},
    }
    return PipelineConfig.from_mapping(raw), raw


class Closable:
    name = "length"

    def __init__(self) -> None:
        self.closed = 0

    def process(self, items: Any) -> None:
        for it in items:
            it.accept(self.name)

    def close(self) -> None:
        self.closed += 1


def _run(cfg: PipelineConfig, raw: dict[str, Any], stages: Any, **kw: Any) -> dict[str, Any]:
    return run(
        cfg,
        source=iter_source(cfg.source),
        stages=stages,
        raw_config=raw,
        config_sha256=config_sha256(raw),
        code={"commit": "test", "dirty": False},
        **kw,
    )


def test_shard_id_base_appends_without_touching_other_ranges(tmp_path: Path) -> None:
    cfg, raw = _cfg(tmp_path)
    stages = build_stages(cfg)
    _run(cfg, raw, stages, shard_id_base=0, write_manifest=False)
    out = Path(cfg.output_dir)
    first = sorted(p.name for p in (out / "shards").glob("*.done.json"))
    assert first == [f"shard-0000{i}.done.json" for i in range(3)]
    assert not (out / "manifest.json").exists()
    summary = _run(cfg, raw, stages, shard_id_base=10, write_manifest=True)
    names = sorted(p.name for p in (out / "shards").glob("*.done.json"))
    assert names == first + [f"shard-000{i}.done.json" for i in (10, 11, 12)]
    assert summary["n_input"] == 10
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["shards"] == [0, 1, 2, 10, 11, 12]
    rows = read_jsonl(out / "manifest" / "shard-00011.jsonl")
    assert rows and all(r["shard"] == 11 for r in rows)


def test_rerun_with_same_base_skips_done_shards(tmp_path: Path) -> None:
    cfg, raw = _cfg(tmp_path)
    stages = build_stages(cfg)
    _run(cfg, raw, stages, shard_id_base=20)
    marker = Path(cfg.output_dir) / "shards" / "shard-00021.done.json"
    before = marker.stat().st_mtime_ns
    _run(cfg, raw, stages, shard_id_base=20)
    assert marker.stat().st_mtime_ns == before


def test_max_shards_guards_the_next_range(tmp_path: Path) -> None:
    cfg, raw = _cfg(tmp_path, count=7)  # 4 shards of 2
    with pytest.raises(RuntimeError, match="max_shards"):
        _run(cfg, raw, build_stages(cfg), shard_id_base=10, max_shards=3)
    out = Path(cfg.output_dir) / "shards"
    assert sorted(p.name for p in out.glob("*.done.json"))[-1] == "shard-00012.done.json"
    with pytest.raises(ValueError):
        _run(cfg, raw, build_stages(cfg), shard_id_base=-1)


def test_close_stages_false_keeps_stages_open(tmp_path: Path) -> None:
    cfg, raw = _cfg(tmp_path)
    stage = Closable()
    _run(cfg, raw, [stage], close_stages=False)
    assert stage.closed == 0
    _run(cfg, raw, [stage], shard_id_base=5)
    assert stage.closed == 1


def test_cli_source_shards_and_shard_id_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "fake_two_shard_source.py").write_text(FAKE_SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    cfg_path = tmp_path / "c.json"
    raw = {
        "name": "t",
        "output_dir": str(tmp_path / "out"),
        "source": {
            "kind": "source",
            "target": "fake_two_shard_source:FakeSource",
        },
        "shard_size": 2,
        "batch_size": 2,
        "stages": {"resample": {"target_sample_rate": 24000}, "length": {"min_sec": 1.0}},
    }
    cfg_path.write_text(json.dumps(raw))
    args = ["--config", str(cfg_path), "--source-shards", "b", "--shard-id-base", "30"]
    assert main(args) == 0
    out = tmp_path / "out"
    assert sorted(p.name for p in (out / "shards").glob("*.done.json")) == [
        "shard-00030.done.json",
        "shard-00031.done.json",
    ]
    rows = read_jsonl(out / "records" / "shard-00030.jsonl")
    assert {r["utterance_id"].split(":")[1] for r in rows} == {"b"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["config"]["source"]["shards"] == ["b"]


FAKE_SOURCE = """
from hojo_jp.data.pipeline.inputs import iter_source


class FakeSource:
    def list_shards(self):
        return ["a", "b"]

    def iter_utterances(self, *, shard, limit=None):
        for utt in iter_source({"kind": "synthetic", "count": 3, "seconds": 1.5}):
            utt.utt_id = f"{shard}:{utt.utt_id}"
            utt.meta["source_shard"] = shard
            yield utt
"""
