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

import csv
import functools
import io
import json
import re
import struct
import zipfile
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from hojo_jp.data.sources.accounting import AccountingOptions, ShardAccounting, ShardReport
from hojo_jp.data.sources.audio import decode_audio
from hojo_jp.data.sources.base import (
    SHARD_POSITION_KEY,
    RawUtterance,
    SelectSpec,
    SourceError,
    as_select,
)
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
    prefetch: int = 0,
) -> Iterator[RawUtterance]:
    """Yield the plan's utterances and reconcile them with the plan.

    Positions count every plan entry (missing ones included), in plan order.
    ``start`` skips that many entries without reading them. ``limit`` caps
    the number yielded. When the plan is exhausted the shard's accounting is
    finalized (``partial`` if ``start > 0`` or the limit cut it short), which may
    raise :class:`~hojo_jp.data.sources.accounting.IncompleteShardError`.

    Each utterance carries ``meta["shard_position"]`` (its plan position, the unit of
    ``start``), so missing entries and decode failures never shift resume cursors.

    ``prefetch > 0`` runs up to that many ``entry.read()`` calls ahead in a thread pool
    (one HTTP request per WAV is latency-bound); the output order is unchanged. At most
    ``prefetch`` entries past ``limit`` may be fetched and discarded.
    """
    acc = ShardAccounting(source, shard)
    produced = 0
    truncated = False
    pending: deque[tuple[int, PlanEntry, Future[bytes] | None]] = deque()
    entries = enumerate(plan)
    pool = ThreadPoolExecutor(max_workers=prefetch) if prefetch > 0 else None

    def fill() -> None:
        while len(pending) < max(1, prefetch):
            try:
                position, entry = next(entries)
            except StopIteration:
                return
            future = None
            if (
                pool is not None
                and position >= start
                and entry.missing_reason is None
                and entry.read is not None
            ):
                future = pool.submit(entry.read)
            pending.append((position, entry, future))

    try:
        while True:
            fill()
            if not pending:
                break
            position, entry, future = pending.popleft()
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
                data = future.result() if future is not None else entry.read()
                wave, rate = decode_audio(data)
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
    finally:
        for _, _, future in pending:
            if future is not None:
                future.cancel()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    reports[shard] = accounting.finalize(acc, partial=truncated or start > 0)


def map_ordered(fn: Callable[[Any], Any], items: Sequence[Any], workers: int) -> list[Any]:
    """``[fn(x) for x in items]`` with up to ``workers`` threads (order kept).

    Exceptions are returned in place of the result (the caller decides).
    """

    def safe(item: Any) -> Any:
        try:
            return fn(item)
        except Exception as error:  # noqa: BLE001 - handed back to the caller
            return error

    if workers <= 1 or len(items) <= 1:
        return [safe(item) for item in items]
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(safe, items))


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


def parse_moe_info(text: str) -> dict[str, dict[str, float]]:
    """``info.csv`` of moe-speech(-plus): ``name,num_files,total_duration_min,f0_mean``."""
    out: dict[str, dict[str, float]] = {}
    for row in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
        name = (row.get("name") or "").strip()
        if not name:
            continue
        values: dict[str, float] = {}
        for key in ("num_files", "total_duration_min", "f0_mean"):
            try:
                values[key] = float(row.get(key) or "nan")
            except ValueError:
                values[key] = float("nan")
        out[name] = values
    return out


def low_f0_characters(info: dict[str, dict[str, float]], max_f0_hz: float) -> list[str]:
    """Characters whose mean F0 is below ``max_f0_hz`` (male voices; survey 3.2 uses 180)."""
    return sorted(k for k, v in info.items() if v.get("f0_mean", float("nan")) < max_f0_hz)


class _CapPolicy:
    """Per-character cap: ``max_seconds_per_speaker`` except for uncapped characters.

    ``uncap_below_f0_hz`` reads ``info_csv`` (path or URL, fetched once) and uncaps the
    characters with a lower mean F0 (male voices are scarce: keep all of them).
    """

    def __init__(
        self,
        fetcher: RangeFetcher,
        max_seconds: float | None,
        uncapped: Sequence[str] | None,
        uncap_below_f0_hz: float | None,
        info_csv: str | None,
    ) -> None:
        self.fetcher = fetcher
        self.max_seconds = max_seconds
        self._uncapped = set(uncapped or [])
        self.uncap_below_f0_hz = uncap_below_f0_hz
        self.info_csv = info_csv
        self._loaded = uncap_below_f0_hz is None

    def _load(self) -> None:
        if self._loaded:
            return
        assert self.info_csv is not None and self.uncap_below_f0_hz is not None
        path = Path(self.info_csv)
        raw = path.read_bytes() if path.is_file() else _fetch_all(self.fetcher, self.info_csv, None)
        info = parse_moe_info(raw.decode("utf-8", errors="replace"))
        self._uncapped |= set(low_f0_characters(info, self.uncap_below_f0_hz))
        self._loaded = True

    def uncapped(self) -> set[str]:
        self._load()
        return set(self._uncapped)

    def cap(self, uuid: str) -> float | None:
        if self.max_seconds is None:
            return None
        self._load()
        return None if uuid in self._uncapped else self.max_seconds


def _scores_member(wav_name: str) -> str:
    return wav_name[:-4] + ".json"


class MoeSpeechSource:
    """``litagin/moe-speech`` (per-file WAV) + ``litagin/moe-speech-metadata`` text.

    Args:
        fetcher: Range fetcher (default: :class:`HttpRangeFetcher` with the HF token).
        shards: Character uuids to use (default: every directory under ``data/``).
        list_shards_fn: ``() -> [uuid]`` override of the repo listing.
        list_files_fn: ``(uuid) -> [(wav file name, size)]`` override of the listing.
        max_seconds_per_speaker: Cap per character, estimated from file sizes, so the
            WAVs beyond the cap are never fetched.
        uncapped_speakers: Characters exempt from the cap.
        uncap_below_f0_hz: Also exempt the characters whose ``f0_mean`` in ``info_csv``
            is below this (male voices; the survey's threshold is 180 Hz).
        info_csv: Path or URL of ``info.csv`` (default: the one in ``repo_id``).
        scores_repo: Read the per-WAV JSON of ``ayousanz/moe-speech-plus``
            (``<uuid>.zip``, central directory + one small range per JSON; the audio
            still comes from ``repo_id``) and apply ``select`` to it, e.g. to drop
            adult content via ``Audio_Emotion_Scores.Sexual*``. The JSON row goes to
            ``meta["scores"]``. WAVs without a JSON get ``{}`` (rules' ``missing``).
        select: Callable or rules (:func:`hojo_jp.data.sources.base.make_select`) on the
            scores row. Requires ``scores_repo``.
        text_field: Take the text from this scores field instead of the transcript
            (e.g. ``anime_whisper_transcription``, which has punctuation).
        prefetch: WAV (and JSON) requests in flight per shard (0 = sequential).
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
        uncapped_speakers: Sequence[str] | None = None,
        uncap_below_f0_hz: float | None = None,
        info_csv: str | None = None,
        scores_repo: str | None = None,
        scores_url_fn: Callable[[str], str] | None = None,
        scores_block_size: int = 8192,
        select: SelectSpec = None,
        text_field: str | None = None,
        prefetch: int = 16,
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
        self.caps = _CapPolicy(
            self.fetcher,
            max_seconds_per_speaker,
            uncapped_speakers,
            uncap_below_f0_hz,
            info_csv or hf_resolve_url(repo_id, "info.csv", revision=revision),
        )
        self.scores_repo = scores_repo
        self._scores_url_fn = scores_url_fn
        self.scores_block_size = scores_block_size
        self.select = as_select(select)
        if self.select is not None and scores_repo is None and scores_url_fn is None:
            raise ValueError("select needs scores_repo (the rows come from moe-speech-plus)")
        self.text_field = text_field
        self.prefetch = max(0, int(prefetch))
        self.accounting = AccountingOptions.of(accounting)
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

    def scores_url(self, uuid: str) -> str:
        if self._scores_url_fn is not None:
            return self._scores_url_fn(uuid)
        assert self.scores_repo is not None
        return hf_resolve_url(self.scores_repo, f"{uuid}.zip", revision=self.revision)

    def _list_files(self, uuid: str) -> list[tuple[str, int]]:
        if self._list_files_fn is not None:
            files = self._list_files_fn(uuid)
        else:
            files = _hf_list_files(self.repo_id, f"data/{uuid}/wav")
        return sorted((n, s) for n, s in files if n.endswith(".wav"))

    def _scores_reader(self, uuid: str) -> Callable[[str], dict[str, Any]] | None:
        """``wav name -> JSON row`` from the moe-speech-plus zip (``{}`` if absent)."""
        if self.scores_repo is None and self._scores_url_fn is None:
            return None
        rf = RangeFile(self.fetcher, self.scores_url(uuid), block_size=self.scores_block_size)
        with zipfile.ZipFile(rf) as zf:
            listing = list_moe_plus_zip(zf)
        by_base = {PurePosixPath(name).name: info for name, info in listing.jsons.items()}

        def read(wav_name: str) -> dict[str, Any]:
            info = by_base.get(_scores_member(wav_name))
            if info is None:
                return {}
            row = json.loads(read_zip_member(rf, info).decode("utf-8"))
            return row if isinstance(row, dict) else {}

        return read

    def _plan(self, uuid: str) -> Iterator[PlanEntry]:
        files = self._list_files(uuid)
        raw = _fetch_all(self.fetcher, self.transcript_url(uuid), None)
        transcript = parse_moe_transcript(raw.decode("utf-8", errors="replace"))
        present = {name for name, _ in files}
        self.caps.max_seconds = self.max_seconds_per_speaker  # may be set after __init__
        cap = self.caps.cap(uuid)
        scores = self._scores_reader(uuid)
        chunk = max(1, self.prefetch) * 4 if scores is not None else max(1, len(files))
        total = 0.0
        capped = False
        for begin in range(0, len(files), chunk):
            part = files[begin : begin + chunk]
            rows: list[Any] = [None] * len(part)
            if scores is not None:
                rows = map_ordered(scores, [n for n, _ in part], self.prefetch)
            for (name, size), row in zip(part, rows, strict=True):
                seconds = wav_seconds_from_size(size)
                if not _cap_ok(total, cap):
                    capped = True
                    break
                if name not in transcript:
                    yield PlanEntry(
                        key=name, expected_seconds=seconds, missing_reason="no_transcript"
                    )
                    continue
                meta: dict[str, Any] = {"repo": self.repo_id, "file": name}
                text = transcript[name]
                if scores is not None:
                    if isinstance(row, BaseException):
                        yield PlanEntry(
                            key=name, expected_seconds=seconds, missing_reason="bad_scores"
                        )
                        continue
                    if self.select is not None and not self.select(row):
                        continue
                    meta["scores"] = row
                    if self.text_field and str(row.get(self.text_field) or "").strip():
                        text = str(row[self.text_field]).strip()
                total += seconds
                url = self.wav_url(uuid, name)
                stem = PurePosixPath(name).stem
                yield PlanEntry(
                    key=name,
                    expected_seconds=seconds,
                    utt_id=f"moe:{uuid}:{stem.rsplit('_', 1)[-1]}",
                    speaker_key=f"moe/{uuid}",
                    text=text,
                    text_source="asr",
                    read=functools.partial(self.fetcher.fetch, url, 0, size),
                    meta=meta,
                )
            if capped:
                break
        if cap is None and self.select is None:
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
            prefetch=self.prefetch,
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
        select: ``(json row) -> bool`` or rules (:func:`~hojo_jp.data.sources.base.make_select`,
            e.g. ``[{field: Audio_Emotion_Scores.Sexual1, max: 0.5}]``); rows returning
            False are not selected.
        max_seconds_per_speaker: Cap per character using the json ``duration``.
        uncapped_speakers / uncap_below_f0_hz / info_csv: as in :class:`MoeSpeechSource`
            (shard names are the zip stems, which match ``info.csv``'s ``name``).
        text_field: JSON field used as ``text``.
        prefetch: JSON and WAV member requests in flight (0 = sequential).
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
        select: SelectSpec = None,
        max_seconds_per_speaker: float | None = None,
        uncapped_speakers: Sequence[str] | None = None,
        uncap_below_f0_hz: float | None = None,
        info_csv: str | None = None,
        text_field: str = "anime_whisper_transcription",
        accounting: AccountingOptions | None = None,
        block_size: int = 256 * 1024,
        prefetch: int = 16,
    ) -> None:
        self.fetcher: RangeFetcher = fetcher if fetcher is not None else HttpRangeFetcher()
        self.repo_id = repo_id
        self.revision = revision
        self._shards = list(shards) if shards is not None else None
        self._list_shards_fn = list_shards_fn
        self._url_fn = url_fn
        self.select = as_select(select)
        self.max_seconds_per_speaker = max_seconds_per_speaker
        self.caps = _CapPolicy(
            self.fetcher,
            max_seconds_per_speaker,
            uncapped_speakers,
            uncap_below_f0_hz,
            info_csv or hf_resolve_url(repo_id, "info.csv", revision=revision),
        )
        self.prefetch = max(0, int(prefetch))
        self.text_field = text_field
        self.accounting = AccountingOptions.of(accounting)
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
        self.caps.max_seconds = self.max_seconds_per_speaker  # may be set after __init__
        cap = self.caps.cap(shard)

        def read_row(info: zipfile.ZipInfo) -> dict[str, Any] | None:
            json_info = listing.jsons.get(info.filename[:-4] + ".json")
            if json_info is None:
                return None
            row = json.loads(read_zip_member(rf, json_info).decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError("json row is not an object")
            return row

        chunk = max(1, self.prefetch) * 4
        total = 0.0
        for begin in range(0, len(listing.wavs), chunk):
            part = listing.wavs[begin : begin + chunk]
            rows = map_ordered(read_row, part, self.prefetch)
            for info, row in zip(part, rows, strict=True):
                if not _cap_ok(total, cap):
                    return
                estimate = wav_seconds_from_size(info.file_size)
                if row is None:
                    yield PlanEntry(
                        key=info.filename, expected_seconds=estimate, missing_reason="no_json"
                    )
                    continue
                if isinstance(row, BaseException):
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
                    meta={
                        "repo": self.repo_id,
                        "zip": f"{shard}.zip",
                        "file": info.filename,
                        **row,
                    },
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
            prefetch=self.prefetch,
        )

    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None, start: int = 0
    ) -> Iterator[RawUtterance]:
        shards = [shard] if shard is not None else self.list_shards()
        return _iter_shards(shards, self._run, start=start, limit=limit)
