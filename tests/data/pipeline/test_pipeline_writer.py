"""Tests for the shard writer (CuteTTS-jp shard-v1 compatible stores, markers, manifest)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hojo_jp.data.pipeline.types import Item
from hojo_jp.data.pipeline.writer import (
    DatasetWriter,
    ShardStoreReader,
    audio_sha256,
    dataset_version,
    read_jsonl,
    utterance_id_of,
)


def make_item(i: int, *, accepted: bool = True, frames: int = 5) -> Item:
    audio = np.linspace(-0.5, 0.5, 24000 + i, dtype=np.float32)
    item = Item(
        source="gol",
        utt_id=f"game{i % 2}:line{i}.wav",
        speaker_key=f"spk{i % 3}",
        text=f"テキスト{i}",
        text_source="script",
        audio=audio,
        sample_rate=24000,
        meta={"audio_ref": f"tars/game.tar::spk/line{i}.wav", "source_shard": "game.tar"},
        orig_sample_rate=48000,
        orig_num_samples=48000 + 2 * i,
    )
    item.accept("resample")
    item.set_metric("quality", "dnsmos_ovrl", 3.2)
    if not accepted:
        item.reject("length", "too_short", duration=0.5)
        return item
    item.reading = "てきすと"
    item.text_analysis = {"schema": 1, "tokens": []}
    item.latent = np.full((frames, 64), 0.1 * i, dtype=np.float32)
    emb = np.zeros(256, dtype=np.float32)
    emb[i % 256] = 1.0
    item.speaker_embedding = emb
    return item


def new_writer(tmp_path: Path) -> DatasetWriter:
    return DatasetWriter(
        tmp_path / "out",
        latent_meta={"vae_checkpoint_sha256": "abc", "preprocessing_version": "hojo-p1"},
        speaker_meta={"speaker_encoder_sha256": "def", "preprocessing_version": "hojo-p1"},
    )


def test_utterance_id_matches_cutetts_convention() -> None:
    item = make_item(3)
    assert utterance_id_of(item) == "gol:game1:line3.wav"
    item.meta["utterance_id"] = "gol:override:x.wav"
    assert utterance_id_of(item) == "gol:override:x.wav"


def test_write_shard_produces_cutetts_compatible_stores(tmp_path: Path) -> None:
    writer = new_writer(tmp_path)
    items = [make_item(i, frames=3 + i) for i in range(4)] + [make_item(9, accepted=False)]
    summary = writer.write_shard(0, items, timings={"features": 1.5}, wall_sec=2.0)
    out = tmp_path / "out"

    meta = json.loads((out / "latents" / "meta.json").read_text())
    assert meta["cache_format"] == "shard-v1"
    assert meta["record_kind"] == "acoustic_latent"
    assert meta["vae_checkpoint_sha256"] == "abc"
    assert meta["dtype"] == "float16" and meta["latent_dim"] == 64
    assert meta["sample_rate"] == 24000 and meta["frame_rate"] == 12.5
    smeta = json.loads((out / "speaker" / "meta.json").read_text())
    assert smeta["record_kind"] == "speaker_embedding"
    assert smeta["embedding_dim"] == 256 and smeta["sample_rate"] == 16000

    # .bin is header-less float16, .idx is "<id>\t<offset>\t<frames>\n"
    idx_lines = (out / "latents" / "shard-00000.idx").read_text().splitlines()
    assert idx_lines[0] == "gol:game0:line0.wav\t0\t3"
    assert idx_lines[1] == f"gol:game1:line1.wav\t{3 * 64 * 2}\t4"
    raw = np.fromfile(out / "latents" / "shard-00000.bin", dtype=np.float16)
    assert raw.size == (3 + 4 + 5 + 6) * 64

    lat = ShardStoreReader(out / "latents")
    assert len(lat) == 4
    np.testing.assert_allclose(lat.read("gol:game0:line2.wav"), 0.2, atol=1e-3)
    assert lat.read("gol:game1:line3.wav").shape == (6, 64)
    spk = ShardStoreReader(out / "speaker")
    assert spk.read("gol:game1:line1.wav").shape == (1, 256)

    assert summary["n_input"] == 5 and summary["n_accepted"] == 4
    assert summary["rejected"] == {"length": {"too_short": 1}}


def test_manifest_text_and_record_files(tmp_path: Path) -> None:
    writer = new_writer(tmp_path)
    items = [make_item(0), make_item(1, accepted=False)]
    writer.write_shard(7, items, timings={}, wall_sec=1.0)
    out = tmp_path / "out"
    rows = read_jsonl(out / "manifest" / "shard-00007.jsonl")
    assert len(rows) == 1
    row = rows[0]
    for key in ("utterance_id", "dataset_id", "audio_ref", "text_raw", "speaker_id"):
        assert key in row
    assert row["dataset_id"] == "gol"
    assert row["sample_rate"] == 48000  # original rate, as in CuteTTS-jp manifests
    assert row["duration"] == pytest.approx(1.0)  # duration of the stored (24 kHz) audio
    assert row["latent_frames"] == 5
    assert row["audio_sha256"] == audio_sha256(items[0].audio)
    assert row["metrics"]["quality.dnsmos_ovrl"] == 3.2

    text_rows = read_jsonl(out / "text" / "shard-00007.jsonl")
    assert text_rows == [
        {
            "utterance_id": "gol:game0:line0.wav",
            "text_raw": "テキスト0",
            "reading": "てきすと",
            "analysis": {"schema": 1, "tokens": []},
        }
    ]
    records = read_jsonl(out / "records" / "shard-00007.jsonl")
    assert [r["accepted"] for r in records] == [True, False]
    assert records[1]["rejected_stage"] == "length"
    assert records[1]["reason"] == "too_short"


def test_done_marker_and_resume_overwrites_partial_shard(tmp_path: Path) -> None:
    writer = new_writer(tmp_path)
    out = tmp_path / "out"
    # Simulate a crash: temp files and a stale idx of shard 1 exist but no done marker.
    (out / "latents").mkdir(parents=True, exist_ok=True)
    (out / "latents" / "shard-00001.idx.tmp").write_text("junk")
    (out / "latents" / "shard-00001.idx").write_text("stale\t0\t1\n")
    assert not writer.is_done(1)
    writer.write_shard(1, [make_item(0)], timings={}, wall_sec=1.0)
    assert writer.is_done(1)
    assert writer.done_shards() == [1]
    assert not (out / "latents" / "shard-00001.idx.tmp").exists()
    assert ShardStoreReader(out / "latents").keys() == ["gol:game0:line0.wav"]
    with pytest.raises(FileExistsError):
        writer.write_shard(1, [make_item(0)], timings={}, wall_sec=1.0)


def test_reopen_with_different_vae_is_refused(tmp_path: Path) -> None:
    new_writer(tmp_path).write_shard(0, [make_item(0)], timings={}, wall_sec=1.0)
    with pytest.raises(ValueError, match="vae_checkpoint_sha256"):
        DatasetWriter(
            tmp_path / "out",
            latent_meta={"vae_checkpoint_sha256": "other", "preprocessing_version": "hojo-p1"},
            speaker_meta={"speaker_encoder_sha256": "def", "preprocessing_version": "hojo-p1"},
        )


def test_accepted_item_without_features_is_written_without_store_rows(tmp_path: Path) -> None:
    writer = new_writer(tmp_path)
    item = make_item(0)
    item.latent = None
    item.speaker_embedding = None
    writer.write_shard(0, [item], timings={}, wall_sec=1.0)
    rows = read_jsonl(tmp_path / "out" / "manifest" / "shard-00000.jsonl")
    assert rows[0]["latent_frames"] is None
    assert len(ShardStoreReader(tmp_path / "out" / "latents")) == 0


def test_dataset_version_is_order_independent_and_sensitive() -> None:
    a = dataset_version("cfg1", "commit1", ["b.tar", "a.tar"])
    assert a == dataset_version("cfg1", "commit1", ["a.tar", "b.tar"])
    assert a != dataset_version("cfg2", "commit1", ["a.tar", "b.tar"])
    assert a != dataset_version("cfg1", "commit2", ["a.tar", "b.tar"])
    assert a != dataset_version("cfg1", "commit1", ["a.tar"])


def test_audio_sha256_uses_pcm16() -> None:
    x = np.array([0.0, 0.3, -0.3], dtype=np.float32)
    assert audio_sha256(x) == audio_sha256(x + 1e-7)  # same PCM16 samples
    assert audio_sha256(x) != audio_sha256(x * 0.5)


def test_write_dataset_manifest(tmp_path: Path) -> None:
    writer = new_writer(tmp_path)
    writer.write_shard(0, [make_item(0), make_item(1, accepted=False)], timings={}, wall_sec=1.0)
    writer.write_shard(1, [make_item(2)], timings={"asr": 3.0}, wall_sec=4.0)
    manifest = writer.write_manifest(
        config={"name": "x"},
        config_sha256="cfg",
        code={"commit": "c0ffee", "dirty": False},
        provenance={"features": {"vae_sha256": "abc"}},
    )
    on_disk = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert on_disk == manifest
    assert manifest["shards"] == [0, 1]
    assert manifest["source_shards"] == ["game.tar"]
    assert manifest["dataset_version"] == dataset_version("cfg", "c0ffee", ["game.tar"])
    totals = manifest["totals"]
    assert totals["n_input"] == 3 and totals["n_accepted"] == 2
    assert totals["stage_seconds"]["asr"] == 3.0


def test_released_audio_keeps_duration_and_hash(tmp_path: Path) -> None:
    item = make_item(0)
    expected = audio_sha256(item.audio)
    duration = item.duration
    item.release_audio()
    assert item.audio.size == 0
    assert item.duration == duration
    new_writer(tmp_path).write_shard(0, [item], timings={}, wall_sec=1.0)
    row = read_jsonl(tmp_path / "out" / "manifest" / "shard-00000.jsonl")[0]
    assert row["audio_sha256"] == expected
    assert row["duration"] == pytest.approx(duration)


def gol_item() -> Item:
    """Shaped like hojo_jp.data.sources.gol output."""
    item = make_item(0)
    item.utt_id = "gol:G1:abcd/voice/x001.wav"
    item.meta = {
        "game_id": "G1",
        "speaker_hash": "abcd",
        "file_path": "voice/x001.wav",
        "tar": "G1_part2.tar",
        "is_generic_speaker": True,
    }
    return item


def test_utterance_id_styles_for_gol_source_ids() -> None:
    item = gol_item()
    assert utterance_id_of(item) == "gol:G1:abcd/voice/x001.wav"  # no double prefix
    assert utterance_id_of(item, "cutetts") == "gol:G1:x001.wav"
    with pytest.raises(ValueError):
        utterance_id_of(item, "nope")


def test_gol_meta_fallbacks_in_manifest(tmp_path: Path) -> None:
    writer = DatasetWriter(
        tmp_path / "out",
        latent_meta={"vae_checkpoint_sha256": "abc", "preprocessing_version": "p"},
        speaker_meta={"speaker_encoder_sha256": "def", "preprocessing_version": "p"},
        id_style="cutetts",
    )
    stats = writer.write_shard(0, [gol_item()], timings={}, wall_sec=1.0)
    row = read_jsonl(tmp_path / "out" / "manifest" / "shard-00000.jsonl")[0]
    assert row["utterance_id"] == "gol:G1:x001.wav"
    assert row["source_utt_id"] == "gol:G1:abcd/voice/x001.wav"
    assert row["audio_ref"] == "G1_part2.tar::abcd/voice/x001.wav"
    assert row["source_shard"] == "G1_part2.tar"
    assert row["game_id"] == "G1"
    assert row["is_generic_speaker"] is True
    assert stats["source_shards"] == ["G1_part2.tar"]
