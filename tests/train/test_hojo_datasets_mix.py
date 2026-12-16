"""Source-weighted mixing (``source_weights``) of the precomputed-latent dataset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.train.datasets import (
    LengthBucketBatchSampler,
    PrecomputedTtsDataset,
    ShardStore,
    SourceMixer,
    make_source_mixer,
)
from hojo_jp.train.model_builder import HOJO_VAE_SHA256
from hojo_jp.train.packing import PromptSpec

from .hojo_fakes import CharTokenizer, write_shard_store

SPEC = PromptSpec(
    prefix_ids=(5, 6, 7),
    after_speaker_ids=(8, 9),
    text_template="<|im_end|>\ntext input:\n{text}\n<|endofprompt|>",
    audio_pad_token_id=0,
    pad_token_id=1,
    ignore_index=-100,
)


def _sources(n_gol: int = 30, n_read: int = 10) -> list[str]:
    return ["gol"] * n_gol + ["read"] * n_read


def _flat(sampler: LengthBucketBatchSampler) -> list[int]:
    return [i for b in sampler for i, _ in b]


# --------------------------------------------------------------------------- mixer


def test_mixer_shares_follow_weights_over_epochs() -> None:
    src = _sources(30, 10)  # natural share 0.75 / 0.25
    mixer = SourceMixer(src, {"gol": 0.4, "read": 0.6}, seed=1)
    assert mixer.samples_per_epoch == 40
    assert mixer.counts == {"gol": 16, "read": 24}
    seen: Counter[str] = Counter()
    for epoch in range(20):
        idx = mixer.indices(epoch)
        assert len(idx) == 40
        seen.update(src[i] for i in idx)
    total = sum(seen.values())
    assert seen["gol"] / total == pytest.approx(0.4, abs=1e-9)
    assert seen["read"] / total == pytest.approx(0.6, abs=1e-9)


def test_mixer_upsamples_with_full_copies_and_subsamples_without_replacement() -> None:
    src = _sources(30, 10)
    idx = SourceMixer(src, {"gol": 0.4, "read": 0.6}, seed=1).indices(0)
    c = Counter(idx.tolist())
    gol = [i for i in c if src[i] == "gol"]
    read = [i for i in range(30, 40)]
    assert len(gol) == 16 and all(c[i] == 1 for i in gol)  # subset, no repeats
    # read: 24 draws of 10 -> every utterance twice, 4 of them a third time
    assert sorted(c[i] for i in read) == [2] * 6 + [3] * 4


def test_mixer_is_a_pure_function_of_seed_and_epoch() -> None:
    src = _sources(30, 10)
    a = SourceMixer(src, {"gol": 0.4, "read": 0.6}, seed=5)
    b = SourceMixer(src, {"gol": 0.4, "read": 0.6}, seed=5)
    assert np.array_equal(a.indices(3), b.indices(3))
    assert not np.array_equal(a.indices(3), a.indices(4))
    c = SourceMixer(src, {"gol": 0.4, "read": 0.6}, seed=6)
    assert not np.array_equal(a.indices(3), c.indices(3))


def test_mixer_samples_per_epoch_and_zero_weight() -> None:
    src = _sources(30, 10)
    mixer = SourceMixer(src, {"gol": 1.0, "read": 0.0}, samples_per_epoch=7)
    idx = mixer.indices(0)
    assert len(idx) == 7
    assert {src[i] for i in idx} == {"gol"}
    # weights are normalised; the counts sum to samples_per_epoch (largest remainder)
    m = SourceMixer(src, {"gol": 2, "read": 1}, samples_per_epoch=10)
    assert sum(m.counts.values()) == 10 and m.counts == {"gol": 7, "read": 3}


@pytest.mark.parametrize(
    ("sources", "weights", "match"),
    [
        (_sources(), {"gol": 1.0}, "no weight for source"),
        (_sources(), {"gol": 1.0, "read": 1.0, "moe": 0.5}, "no utterance"),
        (_sources(), {"gol": 1.0, "read": -1.0}, ">= 0"),
        (_sources(), {"gol": 0.0, "read": 0.0}, "sum to 0"),
        (["gol", ""], {"gol": 1.0}, "<missing>"),
    ],
)
def test_mixer_rejects_bad_weights(
    sources: list[str], weights: dict[str, float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        SourceMixer(sources, weights)


def test_mixer_summary_has_hours() -> None:
    src = _sources(3, 1)
    frames = [450] * 4  # 36 s = 0.01 h each
    s = SourceMixer(src, {"gol": 0.5, "read": 0.5}, frames=frames).summary()
    assert s["samples_per_epoch"] == 4
    assert s["sources"]["gol"]["hours"] == pytest.approx(0.03)
    assert s["sources"]["read"]["per_epoch"] == 2
    assert s["sources"]["read"]["repeat_factor"] == 2.0


# --------------------------------------------------------------------------- sampler


def test_sampler_without_mixer_is_unchanged() -> None:
    lengths = [5, 50, 7, 49, 8, 48, 6, 47, 9, 46, 10, 45]
    a = LengthBucketBatchSampler(lengths, 3, seed=1, bucket_size_multiplier=2)
    b = LengthBucketBatchSampler(lengths, 3, seed=1, bucket_size_multiplier=2, mixer=None)
    for epoch in range(3):
        a.set_epoch(epoch)
        b.set_epoch(epoch)
        assert list(a) == list(b)
    assert sorted(_flat(a)) == list(range(12))


def test_sampler_with_mixer_resumable_sharded_and_weighted() -> None:
    src = _sources(30, 10)
    lengths = list(range(10, 50))
    mixer = SourceMixer(src, {"gol": 0.4, "read": 0.6}, samples_per_epoch=48, seed=2)
    s = LengthBucketBatchSampler(lengths, 4, seed=1, bucket_size_multiplier=3, mixer=mixer)
    s.set_epoch(0)
    e0 = list(s)
    assert len(e0) == len(s) == 12
    assert sorted(_flat(s)) == mixer.indices(0).tolist()
    s.set_epoch(1)
    assert list(s) != e0
    s.set_epoch(0)
    assert list(s) == e0  # resume: same epoch -> same order
    share = Counter(src[i] for i in _flat(s))
    assert share["read"] / 48 == pytest.approx(0.6, abs=0.03)
    r = [
        LengthBucketBatchSampler(lengths, 4, seed=1, rank=k, world_size=2, mixer=mixer)
        for k in range(2)
    ]
    for x in r:
        x.set_epoch(0)
    assert len(r[0]) == len(r[1]) == 6
    batches0 = [tuple(b) for b in r[0]]
    batches1 = [tuple(b) for b in r[1]]
    assert len(batches0) == len(batches1) == 6
    assert not set(batches0) & set(batches1)


# --------------------------------------------------------------------------- dataset


@pytest.fixture
def mixed(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    utts = {f"g{i}": ("gol", "A" if i % 2 else "B", 10 + i) for i in range(6)}
    utts.update({f"r{i}": ("read", "C", 12 + i) for i in range(2)})
    write_shard_store(
        root / "latents",
        {u: rng.normal(size=(n, 64)) for u, (_, _, n) in utts.items()},
        64,
        {"vae_checkpoint_sha256": HOJO_VAE_SHA256},
    )
    spk = {u: (v := rng.normal(size=256)) / np.linalg.norm(v) for u in utts}
    write_shard_store(root / "speaker", spk, 256, {"embedding_dim": 256})
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for u, (source, cluster, _) in utts.items():
            row = {
                "utt_id": u,
                "voice_cluster_id": cluster,
                "split": "train",
                "text_rendered": f"テ'スト{u}",
                "frontend_id": "pre-D+abc",
                "source": source,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return root


def _dataset(root: Path, **kw: Any) -> PrecomputedTtsDataset:
    rows = [json.loads(x) for x in (root / "manifest.jsonl").read_text().splitlines()]
    return PrecomputedTtsDataset(
        rows,
        ShardStore(root / "latents"),
        ShardStore(root / "speaker"),
        CharTokenizer(),
        spec=SPEC,
        max_seq_len=512,
        max_ref_frames=40,
        min_ref_frames=4,
        seed=3,
        **kw,
    )


def test_dataset_records_sources_and_mixer_from_dataset(mixed: Path) -> None:
    ds = _dataset(mixed)
    assert ds.sources() == ["gol"] * 6 + ["read"] * 2
    assert dict(ds.stats.sources) == {"gol": 6, "read": 2}
    assert make_source_mixer(ds, None) is None
    assert "mixing" not in ds.stats.as_dict()
    mixer = make_source_mixer(ds, {"gol": 0.5, "read": 0.5}, samples_per_epoch=10, seed=3)
    assert mixer is not None
    assert mixer.counts == {"gol": 5, "read": 5}
    info = ds.stats.as_dict()["mixing"]
    assert info["sources"]["read"]["utterances"] == 2
    assert info["sources"]["gol"]["hours"] > 0
    with pytest.raises(ValueError, match="no weight"):
        make_source_mixer(ds, {"gol": 1.0})
    with pytest.raises(ValueError, match="needs source_weights"):
        make_source_mixer(ds, None, samples_per_epoch=4)


def test_dataset_custom_source_key(mixed: Path) -> None:
    ds = _dataset(mixed, source_key="corpus")  # rows have no "corpus" field
    assert set(ds.sources()) == {""}
    with pytest.raises(ValueError, match="<missing>"):
        make_source_mixer(ds, {"gol": 1.0})
