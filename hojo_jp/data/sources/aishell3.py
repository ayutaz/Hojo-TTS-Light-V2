"""AISHELL-3 (OpenSLR SLR93, Apache 2.0): Mandarin read speech, 218 speakers, ~85 h.

Chinese replay data (``docs/datasets/replay-en-zh.md``). The official distribution is one
``data_aishell3.tgz`` (19 GB) on OpenSLR; this module never downloads anything. The job
(``scripts/vast_jobs/p4_ingest_replay.sh``) downloads and extracts it, and the adapter
reads the extracted directory::

    <root>/train/content.txt        "SSB00050001.wav<TAB>广 guang3 州 zhou1 女 nv3 ..."
    <root>/train/wav/SSB0005/SSB00050001.wav     (44.1 kHz, 16 bit)
    <root>/test/content.txt, <root>/test/wav/...
    <root>/spk-info.txt             "SSB0005<TAB>A<TAB>female<TAB>north" (optional)

``content.txt`` alternates characters and tone-numbered pinyin; the text is the
characters joined (``广州女...``). Tokens that look like pinyin are dropped even when the
alternation is broken (a line with an English letter or a missing syllable). The
transcripts are manual (``text_source="manual"``) and carry no punctuation.

One shard per speaker (``SSB0005``); both the official train and test speakers are used
for training (the evaluation of this project is Japanese; the replay data is not held out).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from hojo_jp.data.sources.accounting import AccountingOptions, ShardAccounting, ShardReport
from hojo_jp.data.sources.audio import decode_audio
from hojo_jp.data.sources.base import SHARD_POSITION_KEY, RawUtterance, SourceError

__all__ = ["AISHELL3_SPLITS", "Aishell3Entry", "Aishell3Source", "parse_content_line"]

AISHELL3_SPLITS: tuple[str, ...] = ("train", "test")
_PINYIN = re.compile(r"^[a-zü:]+[1-5]$", re.IGNORECASE)


@dataclass(frozen=True)
class Aishell3Entry:
    split: str
    speaker: str
    utt_id: str  # file stem, e.g. SSB00050001
    text: str


def parse_content_line(line: str) -> tuple[str, str] | None:
    """``"SSB00050001.wav\\t广 guang3 州 zhou1"`` -> ``("SSB00050001", "广州")``."""
    line = line.strip().lstrip("﻿")
    if not line:
        return None
    parts = line.split(maxsplit=1)
    if len(parts) < 2:
        return None
    name, rest = parts
    stem = name[:-4] if name.lower().endswith(".wav") else name
    text = "".join(tok for tok in rest.split() if not _PINYIN.match(tok))
    return stem, text


def parse_spk_info(text: str) -> dict[str, dict[str, str]]:
    """``spk-info.txt`` -> ``{speaker: {age_group, gender, accent}}`` (comments skipped)."""
    out: dict[str, dict[str, str]] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split()
        if len(cols) >= 4 and cols[0].startswith("SSB"):
            out[cols[0]] = {"age_group": cols[1], "gender": cols[2], "accent": cols[3]}
    return out


class Aishell3Source:
    """Extracted AISHELL-3 directory. Shards are speaker ids (``SSB0005``)."""

    name = "aishell3"

    def __init__(
        self,
        root: str | Path,
        *,
        splits: Sequence[str] = AISHELL3_SPLITS,
        accounting: AccountingOptions | None = None,
    ) -> None:
        self.root = Path(root).expanduser()
        bad = sorted(set(splits) - set(AISHELL3_SPLITS))
        if bad:
            raise ValueError(f"unknown AISHELL-3 splits {bad}; expected {AISHELL3_SPLITS}")
        self.splits = tuple(splits)
        self.accounting = AccountingOptions.of(accounting)
        self.reports: dict[str, ShardReport] = {}
        self._entries: dict[str, list[Aishell3Entry]] | None = None
        self._spk_info: dict[str, dict[str, str]] | None = None

    def _base(self) -> Path:
        """``root`` or ``root/data_aishell3`` (the tgz's top directory)."""
        for cand in (self.root, self.root / "data_aishell3"):
            if any((cand / s / "content.txt").is_file() for s in self.splits):
                return cand
        raise SourceError(f"no {{train,test}}/content.txt under {self.root}")

    def entries(self) -> dict[str, list[Aishell3Entry]]:
        """Speaker -> entries in file order (cached)."""
        if self._entries is None:
            base = self._base()
            by_speaker: dict[str, list[Aishell3Entry]] = {}
            for split in self.splits:
                path = base / split / "content.txt"
                if not path.is_file():
                    continue
                for line in path.read_text("utf-8").splitlines():
                    parsed = parse_content_line(line)
                    if parsed is None:
                        continue
                    stem, text = parsed
                    speaker = stem[:7]
                    by_speaker.setdefault(speaker, []).append(
                        Aishell3Entry(split, speaker, stem, text)
                    )
            self._entries = {k: by_speaker[k] for k in sorted(by_speaker)}
            info = base / "spk-info.txt"
            self._spk_info = parse_spk_info(info.read_text("utf-8")) if info.is_file() else {}
        return self._entries

    def list_shards(self) -> list[str]:
        return list(self.entries())

    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None, start: int = 0
    ) -> Iterator[RawUtterance]:
        if start and shard is None:
            raise ValueError("start is a position inside one shard; pass shard= too")
        shards = [shard] if shard is not None else self.list_shards()
        remaining = limit
        for name in shards:
            for utt in self._iter_shard(name, remaining, start):
                yield utt
                if remaining is not None:
                    remaining -= 1
            if remaining is not None and remaining <= 0:
                return

    def _iter_shard(self, shard: str, limit: int | None, start: int) -> Iterator[RawUtterance]:
        entries = self.entries().get(shard)
        if entries is None:
            raise SourceError(f"unknown AISHELL-3 speaker {shard!r}")
        base = self._base()
        info = (self._spk_info or {}).get(shard, {})
        acc = ShardAccounting(self.name, shard)
        produced = 0
        stopped = False
        for index, entry in enumerate(entries):
            if index < start:
                continue
            if limit is not None and produced >= limit:
                stopped = True
                break
            acc.expect(0.0)
            path = base / entry.split / "wav" / entry.speaker / f"{entry.utt_id}.wav"
            if not path.is_file():
                acc.miss("audio_missing", 0.0, detail=entry.utt_id)
                continue
            if not entry.text:
                acc.miss("no_text", 0.0, detail=entry.utt_id)
                continue
            try:
                audio, rate = decode_audio(path.read_bytes())
            except SourceError:
                acc.miss("decode_error", 0.0, detail=entry.utt_id)
                continue
            utt = RawUtterance(
                source=self.name,
                utt_id=entry.utt_id,
                speaker_key=f"{self.name}/{entry.speaker}",
                audio=audio,
                sample_rate=rate,
                text=entry.text,
                text_source="manual",
                meta={
                    **info,
                    "language": "zh",
                    "split_orig": entry.split,
                    "shard": shard,
                    "audio_ref": f"{entry.split}/wav/{entry.speaker}/{entry.utt_id}.wav",
                    SHARD_POSITION_KEY: index,
                },
            )
            acc.extracted(utt.duration)
            yield utt
            produced += 1
        self.reports[shard] = self.accounting.finalize(acc, partial=stopped or start > 0)
