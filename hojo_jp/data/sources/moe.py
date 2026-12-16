"""moe-speech adapters.

* :class:`MoeSpeechSource` - the original ``litagin/moe-speech`` (preferred, see
  ``docs/datasets/dataset-survey.md`` 3.3). Audio is one WAV per utterance at
  ``data/<uuid>/wav/<uuid>_<NNN>.wav``; text comes from the gated
  ``litagin/moe-speech-metadata`` (``data/<uuid>/transcript.txt``, lines
  ``<uuid>_000.wav|text``). Each WAV is fetched on its own.
* :class:`MoeSpeechPlusZipSource` - ``ayousanz/moe-speech-plus`` (one ``<uuid8>.zip`` per
  character). The zip's central directory is read first through HTTP Range, then
  each member is fetched with one exact-range request.

Both use ``source="moe"`` and ``speaker_key="moe/<uuid>"`` (same character -> same key).
The text is ASR output in both repos, so ``text_source="asr"``.

:func:`iter_plan` (shared with :mod:`hojo_jp.data.sources.corpus_zip`) runs a per-shard
plan with start/limit handling and index-vs-extracted accounting.
"""

from __future__ import annotations

import functools
import json
import re
import struct
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from hojo_jp.data.sources.accounting import AccountingOptions, ShardAccounting, ShardReport
from hojo_jp.data.sources.audio import decode_audio
from hojo_jp.data.sources.base import SHARD_POSITION_KEY, RawUtterance, SourceError
from hojo_jp.data.sources.http import HttpRangeFetcher, RangeFetcher, RangeFile, hf_resolve_url

MOE_REPO = "litagin/moe-speech"
MOE_METADATA_REPO = "litagin/moe-speech-metadata"
MOE_PLUS_REPO = "ayousanz/moe-speech-plus"

#: moe-speech audio: 44.1 kHz, mono, PCM16 -> bytes per second.
MOE_BYTES_PER_SECOND = 44_100 * 2
_WAV_HEADER = 44


def wav_seconds_from_size(size: int, bytes_per_second: int = MOE_BYTES_PER_SECOND) -> float:
    """Estimate a PCM WAV's duration from its byte size (canonical 44-byte header)."""
    return max(0, size - _WAV_HEADER) / float(bytes_per_second)


_BAK_RE = re.compile(r"\.bak(\.json)?$|\.bak\.[^/]*$")


def is_backup_json(name: str) -> bool:
    """moe-speech-plus zips hold old ``*.bak.json`` / ``*.<ts>.bak.json`` /
    ``*.json.<ts>.bak`` copies next to each real ``.json``; they must be ignored."""
    base = PurePosixPath(name).name
    return ".bak" in base or bool(_BAK_RE.search(base))


# --------------------------------------------------------------------------- plans


@dataclass
class PlanEntry:
    """One selected index entry of a shard.

    Either ``missing_reason`` is set (the index lists it but it cannot be produced),
    or ``read`` returns the encoded audio bytes.
    """

    key: str
    expected_seconds: float
    utt_id: str = ""
    speaker_key: str = ""
    text: str = ""
    text_source: str = "asr"
    read: Callable[[], bytes] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    missing_reason: str | None = None
    is_generic_speaker: bool = False


def iter_plan(
    *,
    source: str,
    shard: str,
    plan: Iterable[PlanEntry],
    start: int,
    limit: int | None,
    accounting: AccountingOptions,
    reports: dict[str, ShardReport],
) -> Iterator[RawUtterance]:
    """Yield the plan's utterances and reconcile them with the plan.

    Positions count every plan entry (missing ones included), in plan order.
    ``start`` skips that many entries without reading them. ``limit`` caps
    the number yielded. When the plan is exhausted the shard's accounting is
    finalized (``partial`` if ``start > 0`` or the limit cut it short), which may
    raise :class:`~hojo_jp.data.sources.accounting.IncompleteShardError`.

    Each utterance carries ``meta["shard_position"]`` (its plan position, the unit of
    ``start``), so missing entries and decode failures never shift resume cursors.
    """
    acc = ShardAccounting(source, shard)
    produced = 0
    truncated = False
    for position, entry in enumerate(plan):
        if position < start:
            acc.expect(entry.expected_seconds)
            continue
        if entry.missing_reason is not None:
            acc.expect(entry.expected_seconds)
            acc.miss(entry.missing_reason, entry.expected_seconds, detail=entry.key)
            continue
        if limit is not None and produced >= limit:
            truncated = True
            break
        acc.expect(entry.expected_seconds)
        assert entry.read is not None
        try:
            wave, rate = decode_audio(entry.read())
        except SourceError as error:
            reason = "decode_error" if "decode" in str(error) else "fetch_error"
            acc.miss(reason, entry.expected_seconds, detail=entry.key)
            continue
        utt = RawUtterance(
            source=source,
            utt_id=entry.utt_id,
            speaker_key=entry.speaker_key,
            audio=wave,
            sample_rate=rate,
            text=entry.text,
            text_source=entry.text_source,
            meta={**entry.meta, SHARD_POSITION_KEY: position},
            is_generic_speaker=entry.is_generic_speaker,
        )
        acc.extracted(utt.duration)
        produced += 1
        yield utt
    reports[shard] = accounting.finalize(acc, partial=truncated or start > 0)


def _iter_shards(
    shards: Sequence[str],
    run: Callable[[str, int, int | None], Iterator[RawUtterance]],
    *,
    start: int,
    limit: int | None,
) -> Iterator[RawUtterance]:
    """Chain shards; ``start`` applies to the first shard only (cursor semantics)."""
    produced = 0
    for i, shard in enumerate(shards):
        remaining = None if limit is None else limit - produced
        if remaining is not None and remaining <= 0:
            return
        for utt in run(shard, start if i == 0 else 0, remaining):
            produced += 1
            yield utt


def _cap_ok(total: float, cap: float | None) -> bool:
    return cap is None or total < cap


# ----------------------------------------------------------------- litagin/moe-speech


def _hf_list_dirs(repo_id: str, path: str) -> list[str]:
    from huggingface_hub import HfApi

    items = HfApi().list_repo_tree(repo_id, repo_type="dataset", path_in_repo=path)
    return sorted(PurePosixPath(item.path).name for item in items if not hasattr(item, "size"))


def _hf_list_files(repo_id: str, path: str) -> list[tuple[str, int]]:
    from huggingface_hub import HfApi

    items = HfApi().list_repo_tree(repo_id, repo_type="dataset", path_in_repo=path)
    return sorted(
        (PurePosixPath(item.path).name, int(item.size)) for item in items if hasattr(item, "size")
    )


def parse_moe_transcript(text: str) -> dict[str, str]:
    """``<uuid>_000.wav|text`` lines -> ``{wav file name: text}``."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip("\r﻿")
        if not line.strip() or "|" not in line:
            continue
        name, transcript = line.split("|", 1)
        out[name.strip()] = transcript.strip()
    return out


def _fetch_all(fetcher: RangeFetcher, url: str, size: int | None) -> bytes:
    if size is None:
        size = fetcher.size(url)
    return fetcher.fetch(url, 0, size)


class MoeSpeechSource:
    """``litagin/moe-speech`` (per-file WAV) + ``litagin/moe-speech-metadata`` text.

    Args:
        fetcher: Range fetcher (default: :class:`HttpRangeFetcher` with the HF token).
        shards: Character uuids to use (default: every directory under ``data/``).
        list_shards_fn: ``() -> [uuid]`` override of the repo listing.
        list_files_fn: ``(uuid) -> [(wav file name, size)]`` override of the listing.
        max_seconds_per_speaker: Cap per character, estimated from file sizes, so the
            WAVs beyond the cap are never fetched.
        accounting: Report path / thresholds for the per-shard reconciliation.
    """

    name = "moe"

    def __init__(
        self,
        *,
        fetcher: RangeFetcher | None = None,
        repo_id: str = MOE_REPO,
        metadata_repo_id: str = MOE_METADATA_REPO,
        revision: str = "main",
        shards: Sequence[str] | None = None,
        list_shards_fn: Callable[[], list[str]] | None = None,
        list_files_fn: Callable[[str], list[tuple[str, int]]] | None = None,
        max_seconds_per_speaker: float | None = None,
        accounting: AccountingOptions | None = None,
    ) -> None:
        self.fetcher: RangeFetcher = fetcher if fetcher is not None else HttpRangeFetcher()
        self.repo_id = repo_id
        self.metadata_repo_id = metadata_repo_id
        self.revision = revision
        self._shards = list(shards) if shards is not None else None
        self._list_shards_fn = list_shards_fn
        self._list_files_fn = list_files_fn
        self.max_seconds_per_speaker = max_seconds_per_speaker
        self.accounting = accounting or AccountingOptions()
        self.reports: dict[str, ShardReport] = {}

    def list_shards(self) -> list[str]:
        if self._shards is not None:
            return list(self._shards)
        if self._list_shards_fn is not None:
            return sorted(self._list_shards_fn())
        return _hf_list_dirs(self.repo_id, "data")

    def wav_url(self, uuid: str, name: str) -> str:
        return hf_resolve_url(self.repo_id, f"data/{uuid}/wav/{name}", revision=self.revision)

    def transcript_url(self, uuid: str) -> str:
        return hf_resolve_url(
            self.metadata_repo_id, f"data/{uuid}/transcript.txt", revision=self.revision
        )

    def _list_files(self, uuid: str) -> list[tuple[str, int]]:
        if self._list_files_fn is not None:
            files = self._list_files_fn(uuid)
        else:
            files = _hf_list_files(self.repo_id, f"data/{uuid}/wav")
        return sorted((n, s) for n, s in files if n.endswith(".wav"))

    def _plan(self, uuid: str) -> Iterator[PlanEntry]:
        files = self._list_files(uuid)
        raw = _fetch_all(self.fetcher, self.transcript_url(uuid), None)
        transcript = parse_moe_transcript(raw.decode("utf-8", errors="replace"))
        present = {name for name, _ in files}
        total = 0.0
        for name, size in files:
            seconds = wav_seconds_from_size(size)
            if not _cap_ok(total, self.max_seconds_per_speaker):
                break
            if name not in transcript:
                yield PlanEntry(key=name, expected_seconds=seconds, missing_reason="no_transcript")
                continue
            total += seconds
            url = self.wav_url(uuid, name)
            stem = PurePosixPath(name).stem
            yield PlanEntry(
                key=name,
                expected_seconds=seconds,
                utt_id=f"moe:{uuid}:{stem.rsplit('_', 1)[-1]}",
                speaker_key=f"moe/{uuid}",
                text=transcript[name],
                text_source="asr",
                read=functools.partial(self.fetcher.fetch, url, 0, size),
                meta={"repo": self.repo_id, "file": name},
            )
        if self.max_seconds_per_speaker is None:
            for name in sorted(set(transcript) - present):
                yield PlanEntry(key=name, expected_seconds=0.0, missing_reason="wav_missing")

    def _run(self, uuid: str, start: int, limit: int | None) -> Iterator[RawUtterance]:
        return iter_plan(
            source=self.name,
            shard=uuid,
            plan=self._plan(uuid),
            start=start,
            limit=limit,
            accounting=self.accounting,
            reports=self.reports,
        )

    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None, start: int = 0
    ) -> Iterator[RawUtterance]:
        shards = [shard] if shard is not None else self.list_shards()
        return _iter_shards(shards, self._run, start=start, limit=limit)


# ------------------------------------------------------------ ayousanz/moe-speech-plus

_LOCAL_HEADER = struct.Struct("<4s5H3I2H")
_LOCAL_SIG = b"PK\x03\x04"


def read_zip_member(rf: RangeFile, info: zipfile.ZipInfo) -> bytes:
    """Read one member with a single exact-range request (local header + data).

    Supports stored and deflated members; the CRC is checked.
    """
    name_len = len(info.orig_filename.encode("utf-8"))
    guess = _LOCAL_HEADER.size + name_len + len(info.extra) + 64 + info.compress_size
    chunk = rf.read_range(info.header_offset, info.header_offset + guess)
    if len(chunk) < _LOCAL_HEADER.size or chunk[:4] != _LOCAL_SIG:
        raise SourceError(f"bad local header for {info.filename}")
    fields = _LOCAL_HEADER.unpack(chunk[: _LOCAL_HEADER.size])
    n, m = fields[-2], fields[-1]
    begin = _LOCAL_HEADER.size + n + m
    end = begin + info.compress_size
    if len(chunk) < end:
        chunk += rf.read_range(info.header_offset + len(chunk), info.header_offset + end)
    data = chunk[begin:end]
    if len(data) != info.compress_size:
        raise SourceError(f"short read for {info.filename}")
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise SourceError(f"unsupported compression {info.compress_type} in {info.filename}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise SourceError(f"CRC mismatch for {info.filename}")
    return data


@dataclass
class ZipListing:
    """Counts from a moe-speech-plus central directory."""

    wavs: list[zipfile.ZipInfo]
    jsons: dict[str, zipfile.ZipInfo]
    backups: int
    others: int


def list_moe_plus_zip(zf: zipfile.ZipFile) -> ZipListing:
    wavs: list[zipfile.ZipInfo] = []
    jsons: dict[str, zipfile.ZipInfo] = {}
    backups = others = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename
        if name.endswith(".wav"):
            wavs.append(info)
        elif is_backup_json(name):
            backups += 1
        elif name.endswith(".json"):
            jsons[name] = info
        else:
            others += 1
    wavs.sort(key=lambda i: i.filename)
    return ZipListing(wavs=wavs, jsons=jsons, backups=backups, others=others)


class MoeSpeechPlusZipSource:
    """``ayousanz/moe-speech-plus``: one ``<uuid8>.zip`` per character, read by Range.

    Args:
        fetcher: Range fetcher (default: :class:`HttpRangeFetcher` with the HF token).
        shards: Zip stems (``<uuid8>``) to use; default lists ``*.zip`` in the repo root.
        url_fn: ``(shard) -> url`` override (default: HF resolve URL of ``<shard>.zip``).
        select: ``(json row) -> bool``; rows returning False are not selected.
        max_seconds_per_speaker: Cap per character using the json ``duration``.
        text_field: JSON field used as ``text``.
    """

    name = "moe"

    def __init__(
        self,
        *,
        fetcher: RangeFetcher | None = None,
        repo_id: str = MOE_PLUS_REPO,
        revision: str = "main",
        shards: Sequence[str] | None = None,
        list_shards_fn: Callable[[], list[str]] | None = None,
        url_fn: Callable[[str], str] | None = None,
        select: Callable[[dict[str, Any]], bool] | None = None,
        max_seconds_per_speaker: float | None = None,
        text_field: str = "anime_whisper_transcription",
        accounting: AccountingOptions | None = None,
        block_size: int = 256 * 1024,
    ) -> None:
        self.fetcher: RangeFetcher = fetcher if fetcher is not None else HttpRangeFetcher()
        self.repo_id = repo_id
        self.revision = revision
        self._shards = list(shards) if shards is not None else None
        self._list_shards_fn = list_shards_fn
        self._url_fn = url_fn
        self.select = select
        self.max_seconds_per_speaker = max_seconds_per_speaker
        self.text_field = text_field
        self.accounting = accounting or AccountingOptions()
        self.block_size = block_size
        self.reports: dict[str, ShardReport] = {}
        self.listings: dict[str, ZipListing] = {}

    def list_shards(self) -> list[str]:
        if self._shards is not None:
            return list(self._shards)
        if self._list_shards_fn is not None:
            return sorted(self._list_shards_fn())
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(self.repo_id, repo_type="dataset", revision=self.revision)
        return sorted(f[:-4] for f in files if f.endswith(".zip") and "/" not in f)

    def url(self, shard: str) -> str:
        if self._url_fn is not None:
            return self._url_fn(shard)
        return hf_resolve_url(self.repo_id, f"{shard}.zip", revision=self.revision)

    def open_listing(self, shard: str) -> tuple[RangeFile, ZipListing]:
        """Read only the central directory of ``<shard>.zip``."""
        rf = RangeFile(self.fetcher, self.url(shard), block_size=self.block_size)
        with zipfile.ZipFile(rf) as zf:
            listing = list_moe_plus_zip(zf)
        self.listings[shard] = listing
        return rf, listing

    def _plan(self, shard: str) -> Iterator[PlanEntry]:
        rf, listing = self.open_listing(shard)
        total = 0.0
        for info in listing.wavs:
            if not _cap_ok(total, self.max_seconds_per_speaker):
                break
            estimate = wav_seconds_from_size(info.file_size)
            json_name = info.filename[:-4] + ".json"
            json_info = listing.jsons.get(json_name)
            if json_info is None:
                yield PlanEntry(
                    key=info.filename, expected_seconds=estimate, missing_reason="no_json"
                )
                continue
            try:
                row = json.loads(read_zip_member(rf, json_info).decode("utf-8"))
            except (SourceError, ValueError):
                yield PlanEntry(
                    key=info.filename, expected_seconds=estimate, missing_reason="bad_json"
                )
                continue
            if self.select is not None and not self.select(row):
                continue
            seconds = float(row.get("duration") or estimate)
            total += seconds
            parts = PurePosixPath(info.filename).parts
            uuid = parts[1] if len(parts) > 2 and parts[0] == "data" else shard
            stem = PurePosixPath(info.filename).stem
            yield PlanEntry(
                key=info.filename,
                expected_seconds=seconds,
                utt_id=f"moe:{uuid}:{stem.rsplit('_', 1)[-1]}",
                speaker_key=f"moe/{uuid}",
                text=str(row.get(self.text_field) or "").strip(),
                text_source="asr",
                read=functools.partial(read_zip_member, rf, info),
                meta={"repo": self.repo_id, "zip": f"{shard}.zip", "file": info.filename, **row},
            )

    def _run(self, shard: str, start: int, limit: int | None) -> Iterator[RawUtterance]:
        return iter_plan(
            source=self.name,
            shard=shard,
            plan=self._plan(shard),
            start=start,
            limit=limit,
            accounting=self.accounting,
            reports=self.reports,
        )

    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None, start: int = 0
    ) -> Iterator[RawUtterance]:
        shards = [shard] if shard is not None else self.list_shards()
        return _iter_shards(shards, self._run, start=start, limit=limit)
