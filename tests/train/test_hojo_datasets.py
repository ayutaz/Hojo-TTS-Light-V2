"""Precomputed shard-v1 dataset -> collate -> loss -> trainer (2 steps, save, resume). CPU only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from hojo_jp.train.config import config_from_dict
from hojo_jp.train.data import TrainData
from hojo_jp.train.datasets import (
    LengthBucketBatchSampler,
    PrecomputedTtsDataset,
    ShardStore,
    VaeMismatchError,
    check_vae_sha256,
    load_pipeline_rows,
)
from hojo_jp.train.losses import FlowMatchingStopLoss
from hojo_jp.train.model_builder import HOJO_VAE_SHA256
from hojo_jp.train.packing import PromptSpec
from hojo_jp.train.trainer import Trainer

from .conftest import train_rows
from .hojo_fakes import CharTokenizer, FakeOnlineTts, write_shard_store

SPEC = PromptSpec(
    prefix_ids=(5, 6, 7),
    after_speaker_ids=(8, 9),
    text_template="<|im_end|>\ntext input:\n{text}\n<|endofprompt|>",
    audio_pad_token_id=0,
    pad_token_id=1,
    ignore_index=-100,
)
# cluster A: 3 utterances, B: 2, C: 1 (no partner)
UTTS = {
    "u0": ("A", "train", 20),
    "u1": ("A", "train", 9),
    "u2": ("A", "train", 14),
    "u3": ("B", "train", 11),
    "u4": ("B", "train", 30),
    "u5": ("C", "train", 12),
    "u6": ("A", "val", 10),
    "u7": ("B", "train", 80),  # too long
}


@pytest.fixture
def tiny(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    latents = {u: rng.normal(size=(n, 64)) for u, (_, _, n) in UTTS.items()}
    spk = {}
    for u in UTTS:
        v = rng.normal(size=256)
        spk[u] = v / np.linalg.norm(v)
    write_shard_store(root / "latents", latents, 64, {"vae_checkpoint_sha256": HOJO_VAE_SHA256})
    write_shard_store(root / "speaker", spk, 256, {"embedding_dim": 256})
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for u, (cluster, split, _) in UTTS.items():
            row = {
                "utt_id": u,
                "text_raw": "テスト",
                "speaker_id": f"spk-{cluster}",
                "voice_cluster_id": cluster,
                "split": split,
                "text_rendered": f"テ'スト{u}",
                "frontend_id": "pre-D+abc",
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return root


def _rows(root: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (root / "manifest.jsonl").read_text().splitlines()]


def _dataset(root: Path, **kw: Any) -> PrecomputedTtsDataset:
    args: dict[str, Any] = {
        "spec": SPEC,
        "max_seq_len": 512,
        "max_target_frames": 60,
        "max_ref_frames": 40,
        "min_ref_frames": 4,
        "seed": 3,
    }
    args.update(kw)
    return PrecomputedTtsDataset(
        _rows(root),
        ShardStore(root / "latents"),
        ShardStore(root / "speaker"),
        CharTokenizer(),
        **args,
    )


def test_shard_store_roundtrip(tiny: Path) -> None:
    store = ShardStore(tiny / "latents")
    assert store.rows("u4") == 30
    a = store.read("u4")
    assert a.shape == (30, 64) and a.dtype == np.float32
    spk = ShardStore(tiny / "speaker").read("u0")
    assert spk.shape == (1, 256)
    assert abs(float(np.linalg.norm(spk)) - 1.0) < 1e-2


def test_vae_sha_mismatch_stops(tiny: Path) -> None:
    meta = ShardStore(tiny / "latents").meta
    check_vae_sha256(meta, HOJO_VAE_SHA256)
    with pytest.raises(VaeMismatchError):
        check_vae_sha256(meta, "0" * 64)
    with pytest.raises(VaeMismatchError):
        check_vae_sha256({}, HOJO_VAE_SHA256)


def test_filtering_split_length_and_partner(tiny: Path) -> None:
    ds = _dataset(tiny)
    kept = {ex.uid for ex in ds.examples}
    assert kept == {"u0", "u1", "u2", "u3", "u4"}
    ex = ds.stats.excluded
    assert ex["other_split"] == 1 and ex["too_long"] == 1 and ex["no_reference_partner"] == 1
    assert dict(ds.stats.frontend_ids) == {"pre-D+abc": 5}
    ds_self = _dataset(tiny, ref_fallback="self")
    assert "u5" in {e.uid for e in ds_self.examples}


def test_exclude_sources_drops_a_corpus_in_every_split(tiny: Path) -> None:
    rows = _rows(tiny)
    for r in rows:
        r["source"] = "jsut" if r["utt_id"] in ("u2", "u6") else "gol"
    ds = PrecomputedTtsDataset(
        rows,
        ShardStore(tiny / "latents"),
        ShardStore(tiny / "speaker"),
        CharTokenizer(),
        spec=SPEC,
        max_seq_len=512,
        max_target_frames=60,
        max_ref_frames=40,
        min_ref_frames=4,
        seed=3,
        exclude_sources=["jsut"],
    )
    assert {ex.uid for ex in ds.examples} == {"u0", "u1", "u3", "u4"}
    assert ds.stats.excluded["excluded_source:jsut"] == 2  # u2 (train) and u6 (val)
    assert "jsut" not in ds.stats.sources


def test_reference_is_other_utterance_same_cluster_and_redrawn(tiny: Path) -> None:
    ds = _dataset(tiny)
    by_uid = {ex.uid: i for i, ex in enumerate(ds.examples)}
    i0 = by_uid["u0"]
    refs = [ds.examples[ds.reference_index(i0, e)].uid for e in range(12)]
    assert all(r in {"u1", "u2"} for r in refs)
    assert set(refs) == {"u1", "u2"}  # not one fixed pair across epochs
    again = [ds.examples[ds.reference_index(i0, e)].uid for e in range(12)]
    assert refs == again  # reproducible (resume)
    other = _dataset(tiny, seed=4)
    assert [other.examples[other.reference_index(i0, e)].uid for e in range(12)] != refs


def test_item_packing_meta_and_silence(tiny: Path) -> None:
    sil = np.full(64, 0.5, dtype=np.float32)
    ds = _dataset(tiny, pad_silence_frames=6, silence_latent=sil)
    i = next(i for i, ex in enumerate(ds.examples) if ex.uid == "u3")
    item = ds[(i, 2)]
    assert item["meta"]["utt_id"] == "u3"
    assert item["meta"]["ref_id"] == "u4"
    assert item["meta"]["frontend_id"] == "pre-D+abc"
    assert item["target_frames"] == 11 + 6
    mask = item["audio_loss_mask"]
    assert int(mask.sum()) == 17
    labels = item["audio_labels"][mask]
    torch.testing.assert_close(labels[-6:], torch.full((6, 64), 0.5))
    stop = item["stop_labels"]
    assert int(stop.sum()) == 1
    # stop is on the position that generates the last (silence) frame
    assert int(stop.nonzero()) == int(mask.nonzero()[-1])
    # reference latents = u4 (30 frames, below max_ref_frames=40)
    assert int(item["speech_mask"].sum()) == 30 + 17 - 1
    spk = ShardStore(tiny / "speaker").read("u4").reshape(-1)
    torch.testing.assert_close(item["speaker_embeddings"], torch.from_numpy(spk))


def test_reference_is_shortened_to_fit_max_seq_len(tiny: Path) -> None:
    ds = _dataset(tiny, max_seq_len=90, max_ref_frames=40, min_ref_frames=4)
    i = next(i for i, ex in enumerate(ds.examples) if ex.uid == "u4")
    item = ds[(i, 0)]
    assert item["input_text_ids"].shape[0] <= 89
    assert int(item["audio_loss_mask"].sum()) == 30  # target never cut
    assert int(item["stop_labels"].sum()) == 1


def test_bucket_sampler_resumable_and_sharded() -> None:
    lengths = [5, 50, 7, 49, 8, 48, 6, 47, 9, 46, 10, 45]
    s = LengthBucketBatchSampler(lengths, 3, seed=1, bucket_size_multiplier=2)
    s.set_epoch(0)
    e0 = list(s)
    s.set_epoch(1)
    e1 = list(s)
    assert len(e0) == len(s) == 4
    assert e0 != e1
    s.set_epoch(0)
    assert list(s) == e0
    assert all(ep == 0 for b in e0 for _, ep in b)
    flat = sorted(i for b in e0 for i, _ in b)
    assert flat == list(range(12))
    for b in e0:  # sorted within chunks -> batch spread smaller than global spread
        lens = [lengths[i] for i, _ in b]
        assert max(lens) - min(lens) <= 43
    r0 = LengthBucketBatchSampler(lengths, 3, seed=1, rank=0, world_size=2)
    r1 = LengthBucketBatchSampler(lengths, 3, seed=1, rank=1, world_size=2)
    assert len(r0) == len(r1) == 2
    ids0 = {i for b in r0 for i, _ in b}
    ids1 = {i for b in r1 for i, _ in b}
    assert not ids0 & ids1


def test_collate_and_loss(tiny: Path) -> None:
    ds = _dataset(tiny)
    batch = ds.collate([ds[(i, 0)] for i in range(3)])
    assert batch["input_text_ids"].shape[0] == 3
    assert batch["meta"]["frontend_id"] == ["pre-D+abc"] * 3
    assert batch["target_frames"].tolist() == [ds.examples[i].frames for i in range(3)]
    pad_rows = batch["attention_mask"] == 0
    assert bool((batch["input_text_ids"][pad_rows] == SPEC.pad_token_id).all())
    torch.manual_seed(0)
    model = FakeOnlineTts(vocab=100, spk_dim=256)
    out = FlowMatchingStopLoss()(model, batch)
    assert torch.isfinite(out["total"])
    assert float(out["truncated_rows"]) == 0.0


def test_pipeline_layout_join(tmp_path: Path) -> None:
    root = tmp_path / "pipe"
    (root / "manifest").mkdir(parents=True)
    (root / "text").mkdir()
    (root / "splits").mkdir()
    (root / "shards").mkdir()
    (root / "shards" / "shard-00000.done.json").write_text("{}")
    (root / "manifest" / "shard-00000.jsonl").write_text(
        json.dumps({"utterance_id": "x:1", "speaker_id": "s", "text_raw": "あ"}) + "\n"
    )
    (root / "manifest" / "shard-00001.jsonl").write_text(  # unfinished shard: ignored
        json.dumps({"utterance_id": "x:2", "speaker_id": "s", "text_raw": "い"}) + "\n"
    )
    (root / "text" / "shard-00000.jsonl").write_text(
        json.dumps({"utterance_id": "x:1", "reading": "あ", "analysis": {"text": "あ"}}) + "\n"
    )
    (root / "splits" / "assignments.jsonl").write_text(
        json.dumps({"utterance_id": "x:1", "split": "train", "voice_cluster_id": "vc:1"}) + "\n"
    )
    rows = load_pipeline_rows(root)
    assert len(rows) == 1
    r = rows[0]
    assert r["split"] == "train" and r["voice_cluster_id"] == "vc:1"
    assert r["analysis"] == {"text": "あ"} and r["reading"] == "あ"


def _trainer_cfg(out: Path, max_steps: int, resume: str = "none") -> Any:
    return config_from_dict(
        {
            "device": "cpu",
            "run": {"output_dir": str(out), "seed": 5, "max_steps": max_steps, "log_every": 1},
            "model": {"target": "hojo_jp.train.model_builder:build_online_tts_model"},
            "loss": {"target": "hojo_jp.train.losses:FlowMatchingStopLoss"},
            "data": {"target": "hojo_jp.train.datasets:build_train_data", "batch_size": 2},
            "optim": {"lr": 1e-3},
            "scheduler": {"warmup_steps": 1, "total_steps": 4},
            "precision": {"mode": "fp32"},
            "checkpoint": {"every": 2, "keep_last": 2, "save_at_end": True, "resume": resume},
            "log": {"tensorboard": False},
            "update_guard": {"action": "off"},
        }
    )


def _train_data(root: Path) -> TrainData:
    ds = _dataset(root)
    lengths = ds.lengths()

    def factory(batch_size: int, **kw: Any) -> LengthBucketBatchSampler:
        return LengthBucketBatchSampler(lengths, batch_size, bucket_size_multiplier=2, **kw)

    return TrainData(ds, ds.collate, factory)


def test_two_steps_save_and_resume_reproduces(tiny: Path, tmp_path: Path) -> None:
    def run(out: Path, steps: int, resume: str = "none") -> Trainer:
        torch.manual_seed(0)
        t = Trainer(
            _trainer_cfg(out, steps, resume),
            model=FakeOnlineTts(vocab=100, spk_dim=256),
            loss_fn=FlowMatchingStopLoss(),
            data=_train_data(tiny),
        )
        res = t.fit()
        assert res.status == "completed"
        return t

    run(tmp_path / "full", 4)
    full = [r["loss/total"] for r in train_rows(tmp_path / "full" / "metrics.jsonl")]
    run(tmp_path / "part", 2)
    ckpts = sorted((tmp_path / "part" / "checkpoints").glob("step-*.pt"))
    assert ckpts and ckpts[-1].name == "step-00000002.pt"
    t = run(tmp_path / "part", 4, resume="auto")
    assert t.resumed_from is not None
    part = [r["loss/total"] for r in train_rows(tmp_path / "part" / "metrics.jsonl")]
    assert len(full) == 4 and len(part) == 4
    assert part == full
    assert all(np.isfinite(full))


def test_pad_mode_floor_repeats_the_utterance_frame_closest_to_silence(tiny: Path) -> None:
    sil = np.full(64, 0.5, dtype=np.float32)
    ds = _dataset(tiny, pad_silence_frames=6, silence_latent=sil, pad_mode="floor")
    i = next(i for i, ex in enumerate(ds.examples) if ex.uid == "u3")
    target = ShardStore(tiny / "latents").read("u3")
    nearest = target[int(np.argmin(((target - sil) ** 2).sum(axis=1)))]
    item = ds[(i, 2)]
    assert item["target_frames"] == 11 + 6
    labels = item["audio_labels"][item["audio_loss_mask"]]
    torch.testing.assert_close(labels[-6:], torch.from_numpy(np.tile(nearest, (6, 1))))
    torch.testing.assert_close(labels[:11], torch.from_numpy(target))
    assert int(item["stop_labels"].sum()) == 1
    with pytest.raises(ValueError, match="pad_mode"):
        _dataset(tiny, pad_silence_frames=6, silence_latent=sil, pad_mode="noise")
