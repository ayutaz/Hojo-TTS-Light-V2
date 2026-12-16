from __future__ import annotations

import torch

from hojo_jp.train.data import (
    ResumableLoader,
    ShuffledBatchSampler,
    infer_batch_size,
    move_to_device,
)
from hojo_jp.train.dummy import DummySpeechDataset


def test_sampler_deterministic_per_epoch_and_sharded() -> None:
    s0 = ShuffledBatchSampler(10, batch_size=2, seed=1, rank=0, world_size=2)
    s1 = ShuffledBatchSampler(10, batch_size=2, seed=1, rank=1, world_size=2)
    s0.set_epoch(0)
    s1.set_epoch(0)
    a, b = list(s0), list(s1)
    flat = [i for batch in a + b for i in batch]
    assert len(flat) == len(set(flat)) == 8  # drop_last; disjoint shards
    s0.set_epoch(0)
    assert list(s0) == a
    s0.set_epoch(1)
    assert list(s0) != a
    assert len(s0) == 2


def test_loader_resume_matches_continuous() -> None:
    ds = DummySpeechDataset(num_samples=10)

    def make() -> ResumableLoader:
        return ResumableLoader(ds, ShuffledBatchSampler(10, 3, seed=5), seed=5)

    full = make()
    seq = [full.next_batch()["text_ids"] for _ in range(7)]  # crosses an epoch boundary
    part = make()
    for _ in range(4):
        part.next_batch()
    state = part.state_dict()
    resumed = make()
    resumed.load_state_dict(state)
    rest = [resumed.next_batch()["text_ids"] for _ in range(3)]
    for x, y in zip(seq[4:], rest, strict=True):
        assert torch.equal(x, y)
    assert state["epoch"] == 1 and state["batch_in_epoch"] == 1


def test_infer_batch_size_and_move() -> None:
    batch = {"a": [torch.zeros(5, 2)], "b": (torch.ones(5),), "c": "text"}
    assert infer_batch_size(batch) == 5
    moved = move_to_device(batch, torch.device("cpu"))
    assert moved["c"] == "text" and moved["a"][0].shape == (5, 2)
