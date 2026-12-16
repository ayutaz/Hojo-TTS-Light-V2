"""Resumable data iteration (epoch / batch position is checkpointed)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sized
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

import torch
from torch.utils.data import DataLoader, Dataset, Sampler


@runtime_checkable
class ResumableBatchSampler(Protocol):
    """Yields lists of dataset keys (indices, or e.g. ``(index, epoch)`` tuples).

    The order must be a pure function of the epoch.
    """

    def set_epoch(self, epoch: int) -> None: ...

    def __iter__(self) -> Iterator[list[Any]]: ...

    def __len__(self) -> int: ...


class ShuffledBatchSampler:
    """Seeded per-epoch shuffle, sharded by rank (like DistributedSampler) then batched."""

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if num_samples < 1:
            raise ValueError("dataset is empty")
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _indices(self) -> list[int]:
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.num_samples, generator=g).tolist()
        else:
            order = list(range(self.num_samples))
        per_rank = self.num_samples // self.world_size
        order = order[: per_rank * self.world_size]
        return order[self.rank :: self.world_size]

    def __iter__(self) -> Iterator[list[int]]:
        idx = self._indices()
        for i in range(0, len(idx), self.batch_size):
            batch = idx[i : i + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                break
            yield batch

    def __len__(self) -> int:
        n = self.num_samples // self.world_size
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)


@dataclass
class TrainData:
    """What a data factory may return instead of a bare Dataset."""

    dataset: Dataset[Any]
    collate_fn: Callable[[list[Any]], Any] | None = None
    # Built per (seed, rank, world_size, batch_size); default: ShuffledBatchSampler.
    batch_sampler_factory: Callable[..., ResumableBatchSampler] | None = None


class _SkipSampler(Sampler[list[Any]]):
    def __init__(self, inner: ResumableBatchSampler, start: int) -> None:
        self.inner = inner
        self.start = start

    def __iter__(self) -> Iterator[list[Any]]:
        for i, batch in enumerate(self.inner):
            if i >= self.start:
                yield batch

    def __len__(self) -> int:
        return max(0, len(self.inner) - self.start)


class ResumableLoader:
    """Infinite batch stream over epochs whose position can be saved and restored.

    Each epoch gets a fresh DataLoader with ``generator`` seeded by ``seed + epoch`` so
    worker seeds do not consume the global RNG (keeps resume bit-exact). With workers,
    per-sample randomness should be derived from (seed, epoch, index) inside the dataset.
    """

    def __init__(
        self,
        dataset: Dataset[Any],
        batch_sampler: ResumableBatchSampler,
        *,
        seed: int = 0,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        if len(batch_sampler) == 0:
            raise ValueError("batch sampler yields no batch (dataset smaller than batch?)")
        self.dataset = dataset
        self.batch_sampler = batch_sampler
        self.seed = seed
        self.collate_fn = collate_fn
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.epoch = 0
        self.batch_in_epoch = 0
        self._iter: Iterator[Any] | None = None

    def _start_epoch(self) -> None:
        self.batch_sampler.set_epoch(self.epoch)
        loader: DataLoader[Any] = DataLoader(
            self.dataset,
            batch_sampler=_SkipSampler(self.batch_sampler, self.batch_in_epoch),
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            generator=torch.Generator().manual_seed(self.seed + self.epoch),
        )
        self._iter = iter(loader)

    def next_batch(self) -> Any:
        for _ in range(2):
            if self._iter is None:
                self._start_epoch()
            assert self._iter is not None
            try:
                batch = next(self._iter)
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self._iter = None
                continue
            self.batch_in_epoch += 1
            return batch
        raise RuntimeError("empty epoch")

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch}

    def load_state_dict(self, state: Mapping[str, int]) -> None:
        self.epoch = int(state["epoch"])
        self.batch_in_epoch = int(state["batch_in_epoch"])
        self._iter = None


def move_to_device(batch: Any, device: torch.device, non_blocking: bool = False) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=non_blocking)
    if isinstance(batch, Mapping):
        return {k: move_to_device(v, device, non_blocking) for k, v in batch.items()}
    if isinstance(batch, tuple) and hasattr(batch, "_fields"):
        return type(batch)(*(move_to_device(v, device, non_blocking) for v in batch))
    if isinstance(batch, list | tuple):
        return type(batch)(move_to_device(v, device, non_blocking) for v in batch)
    return batch


def infer_batch_size(batch: Any) -> int:
    """dim 0 of the first tensor found (dict values, lists, tuples)."""
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.dim() > 0 else 1
    values: list[Any]
    if isinstance(batch, Mapping):
        values = list(batch.values())
    elif isinstance(batch, list | tuple):
        values = list(batch)
    else:
        raise ValueError(f"cannot infer batch size from {type(batch).__name__}")
    for v in values:
        try:
            return infer_batch_size(v)
        except ValueError:
            continue
    raise ValueError("no tensor found in batch")


def dataset_length(dataset: Dataset[Any]) -> int:
    return len(cast(Sized, dataset))
