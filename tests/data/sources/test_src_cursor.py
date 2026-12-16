"""Resume cursors."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from hojo_jp.data.sources.base import RawUtterance
from hojo_jp.data.sources.cursor import CursorStore, iter_resumable


def _utt(shard: str, i: int) -> RawUtterance:
    return RawUtterance(
        source="toy",
        utt_id=f"{shard}:{i}",
        speaker_key=f"toy/{shard}",
        audio=np.zeros(10, dtype=np.float32),
        sample_rate=10,
        text="あ",
        text_source="manual",
    )


class ToySource:
    def __init__(self, sizes: dict[str, int]) -> None:
        self.sizes = sizes
        self.produced: list[str] = []

    def list_shards(self) -> list[str]:
        return sorted(self.sizes)

    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None, start: int = 0
    ) -> Iterator[RawUtterance]:
        shards = [shard] if shard else self.list_shards()
        n = 0
        for s in shards:
            for i in range(start, self.sizes[s]):
                if limit is not None and n >= limit:
                    return
                self.produced.append(f"{s}:{i}")
                n += 1
                yield _utt(s, i)


def test_store_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "cursor.json"
    store = CursorStore(path)
    store.advance("toy", "a", 3, last_utt_id="a:2")
    store.mark_done("toy", "b")
    store.save()
    again = CursorStore(path)
    assert again.get("toy", "a").position == 3
    assert again.get("toy", "a").last_utt_id == "a:2"
    assert again.get("toy", "b").done
    assert again.get("toy", "c").position == 0


def test_resume_after_interrupt(tmp_path: Path) -> None:
    path = tmp_path / "cursor.json"
    src = ToySource({"a": 5, "b": 3})
    store = CursorStore(path)
    seen = []
    for _shard, _pos, utt in iter_resumable(src, store, source_name="toy"):
        seen.append(utt.utt_id)
        if utt.utt_id == "a:2":
            break  # simulated crash while a:2 is processed -> a:2 is NOT committed
    assert seen == ["a:0", "a:1", "a:2"]

    src2 = ToySource({"a": 5, "b": 3})
    store2 = CursorStore(path)
    assert store2.get("toy", "a").position == 2
    rest = [u.utt_id for _, _, u in iter_resumable(src2, store2, source_name="toy")]
    assert rest == ["a:2", "a:3", "a:4", "b:0", "b:1", "b:2"]
    # start= was used, so nothing before a:2 was re-fetched.
    assert src2.produced[0] == "a:2"
    assert CursorStore(path).get("toy", "a").done
    assert CursorStore(path).get("toy", "b").done
    # Fully done: nothing more.
    assert (
        list(iter_resumable(ToySource({"a": 5, "b": 3}), CursorStore(path), source_name="toy"))
        == []
    )


class NoStartSource(ToySource):
    def iter_utterances(  # type: ignore[override]
        self, *, shard: str | None = None, limit: int | None = None
    ) -> Iterator[RawUtterance]:
        return super().iter_utterances(shard=shard, limit=limit)


def test_resume_without_start_support_skips_manually(tmp_path: Path) -> None:
    store = CursorStore(tmp_path / "c.json")
    store.advance("toy", "a", 3)
    src = NoStartSource({"a": 5})
    out = [u.utt_id for _, _, u in iter_resumable(src, store, source_name="toy")]
    assert out == ["a:3", "a:4"]


def test_manual_commit_mode(tmp_path: Path) -> None:
    store = CursorStore(tmp_path / "c.json")
    src = ToySource({"a": 4})
    it = iter_resumable(src, store, source_name="toy", autocommit=False)
    for _shard, _pos, _utt in it:
        pass
    # Shard completion is still recorded, positions are the caller's job.
    assert CursorStore(tmp_path / "c.json").get("toy", "a").done
