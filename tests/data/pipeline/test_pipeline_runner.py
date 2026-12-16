"""End-to-end tests of the runner, config and CLI with light stages (no model weights)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.data.pipeline.cli import format_summary, main
from hojo_jp.data.pipeline.config import PipelineConfig, config_sha256, load_config
from hojo_jp.data.pipeline.inputs import iter_source
from hojo_jp.data.pipeline.runner import build_stages, run, summarize
from hojo_jp.data.pipeline.types import Item
from hojo_jp.data.pipeline.writer import ShardStoreReader, read_jsonl


class FakeFeatures:
    name = "features"
    provenance = {"vae_sha256": "vae-sha", "speaker_encoder_sha256": "spk-sha"}

    def __init__(self, fail_on: str | None = None) -> None:
        self.seen: list[str] = []
        self.fail_on = fail_on

    def process(self, items: Sequence[Item]) -> None:
        for it in items:
            if self.fail_on is not None and it.utt_id == self.fail_on:
                raise RuntimeError("simulated crash")
            self.seen.append(it.utt_id)
            frames = -(-it.num_samples // 1920)
            it.latent = np.full((frames, 64), 0.5, dtype=np.float32)
            emb = np.zeros(256, dtype=np.float32)
            emb[0] = 1.0
            it.speaker_embedding = emb
            it.accept(self.name)


def make_cfg(tmp_path: Path, **over: Any) -> tuple[PipelineConfig, dict[str, Any]]:
    raw: dict[str, Any] = {
        "name": "t",
        "output_dir": str(tmp_path / "out"),
        "source": {"kind": "synthetic", "count": 7, "seconds": 1.5, "per_source_shard": 4},
        "shard_size": 3,
        "batch_size": 2,
        "stages": {
            "resample": {"target_sample_rate": 24000},
            "trim": {"method": "energy"},
            "loudness": {"target_lufs": -23.0},
            "length": {"min_sec": 1.0, "max_sec": 20.0},
        },
    }
    raw.update(over)
    return PipelineConfig.from_mapping(raw), raw


def run_once(cfg: PipelineConfig, raw: dict[str, Any], features: FakeFeatures) -> dict[str, Any]:
    stages = build_stages(cfg, overrides={"features": features})
    return run(
        cfg,
        source=iter_source(cfg.source),
        stages=stages,
        raw_config=raw,
        config_sha256=config_sha256(raw),
        code={"commit": "test", "dirty": False},
    )


def test_config_rejects_unknown_stage_and_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown stages"):
        PipelineConfig.from_mapping({"output_dir": "x", "stages": {"denoise": {}}})
    with pytest.raises(ValueError, match="top-level"):
        PipelineConfig.from_mapping({"output_dir": "x", "shards": 3})
    cfg, _ = make_cfg(tmp_path)
    assert cfg.stage_enabled("trim") and not cfg.stage_enabled("asr")
    cfg.stages["trim"]["enabled"] = False
    assert not cfg.stage_enabled("trim")


def test_config_hash_ignores_runtime_keys(tmp_path: Path) -> None:
    _, raw = make_cfg(tmp_path)
    other = {**raw, "output_dir": "/elsewhere", "batch_size": 99, "limit_hours": 1}
    assert config_sha256(raw) == config_sha256(other)
    changed = {**raw, "shard_size": 4}
    assert config_sha256(raw) != config_sha256(changed)


def test_run_writes_all_shards_and_summary(tmp_path: Path) -> None:
    cfg, raw = make_cfg(tmp_path)
    feats = FakeFeatures()
    summary = run_once(cfg, raw, feats)
    out = tmp_path / "out"
    assert summary["shards"] == 3  # 7 inputs / 3 per shard
    assert summary["n_input"] == 7 and summary["n_accepted"] == 7
    assert [s["stage"] for s in summary["stages"]] == [
        "resample",
        "trim",
        "loudness",
        "length",
        "features",
    ]
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["shards"] == [0, 1, 2]
    assert manifest["source_shards"] == ["synthetic-000", "synthetic-001"]
    assert manifest["provenance"]["features"]["vae_sha256"] == "vae-sha"
    assert json.loads((out / "latents" / "meta.json").read_text())["vae_checkpoint_sha256"] == (
        "vae-sha"
    )
    lat = ShardStoreReader(out / "latents")
    assert len(lat) == 7
    row = read_jsonl(out / "manifest" / "shard-00000.jsonl")[0]
    assert row["utterance_id"] == "synthetic:s000:000000.wav"
    assert row["sample_rate"] == 48000
    assert row["latent_frames"] == lat.read(row["utterance_id"]).shape[0]
    # trimming removed the 0.3 s pads (about 0.6 s minus margins)
    assert row["duration"] < row["orig_duration"] - 0.2
    assert "trim.leading_sec" in row["metrics"]
    text = format_summary(summary)
    assert "s per input hour" in text and "features" in text


def test_rejections_are_counted_per_stage(tmp_path: Path) -> None:
    cfg, raw = make_cfg(tmp_path)
    cfg.stages["length"]["min_sec"] = 1.9  # 2.1 s inputs are about 1.7 s after trimming
    summary = run_once(cfg, raw, FakeFeatures())
    length = next(s for s in summary["stages"] if s["stage"] == "length")
    assert length["rejected"] == 7 and length["reasons"] == {"too_short": 7}
    feats = next(s for s in summary["stages"] if s["stage"] == "features")
    assert feats["reached"] == 0
    assert summary["acceptance_rate"] == 0.0
    recs = read_jsonl(tmp_path / "out" / "records" / "shard-00000.jsonl")
    assert all(r["reason"] == "too_short" for r in recs)


def test_resume_skips_done_shards_after_crash(tmp_path: Path) -> None:
    cfg, raw = make_cfg(tmp_path)
    crashing = FakeFeatures(fail_on="s001:000004.wav")  # second shard (inputs 3..5)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_once(cfg, raw, crashing)
    out = tmp_path / "out"
    assert [p.name for p in sorted((out / "shards").glob("*.done.json"))] == [
        "shard-00000.done.json"
    ]
    again = FakeFeatures()
    summary = run_once(cfg, raw, again)
    assert "s000:000000.wav" not in again.seen  # shard 0 was not reprocessed
    assert len(again.seen) == 4
    assert summary["n_input"] == 7
    assert len(ShardStoreReader(out / "latents")) == 7


def test_workers_split_shards(tmp_path: Path) -> None:
    cfg, raw = make_cfg(tmp_path)
    for idx in (0, 1):
        stages = build_stages(cfg, overrides={"features": FakeFeatures()})
        run(
            cfg,
            source=iter_source(cfg.source),
            stages=stages,
            raw_config=raw,
            config_sha256=config_sha256(raw),
            code={"commit": "test"},
            num_workers=2,
            worker_index=idx,
        )
    stats = [json.loads(p.read_text()) for p in sorted((tmp_path / "out" / "shards").glob("*"))]
    assert [s["shard"] for s in stats] == [0, 1, 2]
    assert summarize(stats, ["features"])["n_input"] == 7


def test_limit_hours_stops_early(tmp_path: Path) -> None:
    cfg, raw = make_cfg(tmp_path, limit_hours=0.0001)  # 0.36 s -> stop after first shard
    summary = run_once(cfg, raw, FakeFeatures())
    assert summary["shards"] == 1


def test_cli_runs_from_yaml_and_writes_summary(tmp_path: Path, capsys: Any) -> None:
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(
        f"""
name: cli
output_dir: {tmp_path / "cli_out"}
source: {{kind: synthetic, count: 4, seconds: 1.5}}
shard_size: 2
stages:
  resample: {{}}
  trim: {{method: energy}}
  length: {{min_sec: 0.5}}
  loudness: {{enabled: false}}
""",
        encoding="utf-8",
    )
    cfg, _ = load_config(cfg_path)
    assert not cfg.stage_enabled("loudness")
    assert main(["--config", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    assert "inputs=4 accepted=4" in out
    summary = json.loads((tmp_path / "cli_out" / "stats" / "summary.json").read_text())
    assert summary["n_accepted"] == 4
    assert main(["--config", str(cfg_path), "--summary-only"]) == 0


class SpeakerFeatures(FakeFeatures):
    """Embedding depends on the speaker key, so clustering has something to find."""

    def process(self, items: Sequence[Item]) -> None:
        super().process(items)
        for it in items:
            emb = np.zeros(256, dtype=np.float32)
            emb[int(it.speaker_key[-1])] = 1.0
            it.speaker_embedding = emb


def test_postprocess_writes_leak_free_splits(tmp_path: Path) -> None:
    from hojo_jp.data.pipeline.postprocess import postprocess

    cfg, raw = make_cfg(
        tmp_path,
        source={"kind": "synthetic", "count": 16, "seconds": 1.5},
        shard_size=8,
    )
    run_once(cfg, raw, SpeakerFeatures())
    report = postprocess(
        tmp_path / "out", {"ratios": {"train": 0.5, "val": 0.25, "test": 0.25}, "seed": 1}
    )
    rows = read_jsonl(tmp_path / "out" / "splits" / "assignments.jsonl")
    assert len(rows) == 16
    assert report["summary"]["clusters"]  # 4 synthetic speakers
    assert {r["split_group_id"] for r in rows} == {f"sg:synthetic/spk{i}" for i in range(4)}
    by_group: dict[str, set[str]] = {}
    for r in rows:
        if r["split"] is not None:
            by_group.setdefault(r["split_group_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_group.values())  # no speaker leak
    assert report["summary"]["leakage_ok"] is True
    assert (tmp_path / "out" / "splits" / "report.json").is_file()


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).parents[3] / "configs" / "data").glob("*.yaml")), ids=str
)
def test_shipped_configs_are_valid(path: Path) -> None:
    import importlib

    from hojo_jp.data.pipeline.runner import STAGE_FACTORIES

    cfg, _ = load_config(path)
    for name in cfg.stages:
        module, _stage, config_cls = STAGE_FACTORIES[name]
        getattr(importlib.import_module(module), config_cls).from_mapping(cfg.stage_section(name))


class FakeSource:
    """Implements the hojo_jp.data.sources Source protocol."""

    def __init__(self, n: int = 2) -> None:
        self.n = n

    def list_shards(self) -> list[str]:
        return ["b", "a"]

    def iter_utterances(self, *, shard: str | None = None, limit: int | None = None) -> Any:
        from hojo_jp.data.pipeline.inputs import SimpleUtterance

        for i in range(self.n if limit is None else min(limit, self.n)):
            yield SimpleUtterance(
                source="fake",
                utt_id=f"fake:{shard}:{i}",
                speaker_key=f"fake/{shard}",
                audio=np.zeros(160, dtype=np.float32),
                sample_rate=16000,
                text="あ",
                meta={},
            )


def test_source_kind_iterates_adapter_shards() -> None:
    utts = list(
        iter_source({"kind": "source", "target": f"{__name__}:FakeSource", "kwargs": {"n": 3}})
    )
    assert [u.utt_id for u in utts][:2] == ["fake:b:0", "fake:b:1"]
    assert len(utts) == 6
    assert utts[0].meta["source_shard"] == "b"
    limited = list(
        iter_source(
            {
                "kind": "source",
                "target": f"{__name__}:FakeSource",
                "shards": ["a"],
                "limit_per_shard": 1,
            }
        )
    )
    assert [u.utt_id for u in limited] == ["fake:a:0"]


def test_real_raw_utterance_is_accepted_when_sources_package_exists() -> None:
    base = pytest.importorskip("hojo_jp.data.sources.base")
    raw = base.RawUtterance(
        source="gol",
        utt_id="gol:G:s/x.wav",
        speaker_key="gol/G/s",
        audio=np.zeros(16000, dtype=np.float32),
        sample_rate=16000,
        text="テスト",
        text_source="script",
        is_generic_speaker=True,
    )
    item = Item.from_raw(raw)
    assert item.meta["is_generic_speaker"] is True
    assert item.duration == 1.0
