"""Resume cursors: which shard has been processed up to which position.

A position is the number of utterances of the shard (in the adapter's deterministic
order) that the consumer has finished. ``iter_resumable`` commits position ``k`` when
the consumer asks for item ``k`` (so item ``k - 1`` is done), marks the shard done
after its last item, and writes the JSON file atomically. When an adapter can skip
entries (missing member, decode error) it tags each utterance with
``meta["shard_position"]`` (index in the shard's selection order) and interprets
``start`` the same way, so positions stay consistent across skips.
"""

from __future__ import annotations

import inspect
import json
import os
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hojo_jp.data.sources.base import SHARD_POSITION_KEY, RawUtterance, Source


@dataclass
class ShardCursor:
    position: int = 0
    done: bool = False
    last_utt_id: str | None = None


class CursorStore:
    """JSON file ``{source: {shard: {position, done, last_utt_id}}}``."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._data: dict[str, dict[str, ShardCursor]] = {}
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for source, shards in raw.items():
                self._data[source] = {k: ShardCursor(**v) for k, v in shards.items()}

    def get(self, source: str, shard: str) -> ShardCursor:
        return self._data.get(source, {}).get(shard, ShardCursor())

    def _slot(self, source: str, shard: str) -> ShardCursor:
        return self._data.setdefault(source, {}).setdefault(shard, ShardCursor())

    def advance(
        self, source: str, shard: str, position: int, last_utt_id: str | None = None
    ) -> None:
        slot = self._slot(source, shard)
        slot.position = position
        if last_utt_id is not None:
            slot.last_utt_id = last_utt_id

    def mark_done(self, source: str, shard: str) -> None:
        self._slot(source, shard).done = True

    def save(self) -> None:
        payload: dict[str, Any] = {
            source: {shard: asdict(cur) for shard, cur in sorted(shards.items())}
            for source, shards in sorted(self._data.items())
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)


def _accepts_start(source: Source) -> bool:
    try:
        return "start" in inspect.signature(source.iter_utterances).parameters
    except (TypeError, ValueError):
        return False


def iter_resumable(
    source: Source,
    store: CursorStore,
    *,
    source_name: str,
    shards: Iterable[str] | None = None,
    autocommit: bool = True,
    save_every_s: float = 30.0,
) -> Iterator[tuple[str, int, RawUtterance]]:
    """Yield ``(shard, position, utterance)`` for every not yet processed item.

    With ``autocommit=False`` the caller commits positions itself
    (``store.advance(...); store.save()``), e.g. after a batched write; shard
    completion is still recorded here.
    """
    use_start = _accepts_start(source)
    last_save = time.monotonic()
    try:
        for shard in list(shards) if shards is not None else source.list_shards():
            cursor = store.get(source_name, shard)
            if cursor.done:
                continue
            begin = cursor.position
            if use_start:
                items: Iterator[RawUtterance] = source.iter_utterances(  # type: ignore[call-arg]
                    shard=shard, start=begin
                )
                position = begin
            else:
                items = source.iter_utterances(shard=shard)
                position = 0
            prev_id: str | None = None
            for utt in items:
                # Adapters that may skip entries (missing members, decode errors) tag
                # each utterance with its position in the shard's selection order.
                tagged = utt.meta.get(SHARD_POSITION_KEY)
                if isinstance(tagged, int):
                    position = tagged
                if position < begin:
                    position += 1
                    continue
                if autocommit:
                    store.advance(source_name, shard, position, prev_id)
                    if time.monotonic() - last_save >= save_every_s:
                        store.save()
                        last_save = time.monotonic()
                yield shard, position, utt
                prev_id = utt.utt_id
                position += 1
            if autocommit:
                store.advance(source_name, shard, position, prev_id)
            store.mark_done(source_name, shard)
            store.save()
            last_save = time.monotonic()
    finally:
        store.save()
