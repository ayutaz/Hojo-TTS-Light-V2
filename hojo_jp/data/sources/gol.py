"""midralab/gol-dataset: Range-based tar offset index and selective extraction.

Layout of one tar (measured): ``index.json`` first (list of ``{Speaker, Text,
FilePath, Duration}`` where ``FilePath`` is the bare file name), then
``<speaker_hash>/<FilePath>`` WAV members (44.1 / 48 kHz, PCM32, mono) grouped by
speaker, every member preceded by its own PAX header. Large games are split into
``<game>_part1.tar`` / ``<game>_part2.tar``.

Instead of downloading whole tars (avg 11.7 GB), :func:`build_tar_index` walks the
tar headers with HTTP Range requests (about one request per member: the PAX header,
its record and the real header fit in one small window) and records each member's
data offset. The index is saved as JSON (``.json.gz``) and reused. Extraction then
fetches only the selected speakers' members, merging neighbouring members into one
Range request.

Shards are **games**, not tars: all parts of a split game are read together and
index entries are matched against the union of their members. (CuteTTS-jp used tar
names as game IDs and silently lost 170 h of split games.)

Speaker hashes are ``SHA-256(display name)[:32].upper()`` (measured by CuteTTS-jp,
Apache-2.0); the generic-label list below is taken from CuteTTS-jp
``cutetts/training/text_rules.py``.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import random
import re
import tarfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from hojo_jp.data.sources.accounting import AccountingOptions, ShardAccounting, ShardReport
from hojo_jp.data.sources.audio import decode_audio
from hojo_jp.data.sources.base import SHARD_POSITION_KEY, RawUtterance, SourceError
from hojo_jp.data.sources.http import HttpRangeFetcher, LocalFetcher, RangeFetcher, hf_resolve_url

GOL_REPO = "midralab/gol-dataset"
INDEX_VERSION = 1
BLOCK = 512

GENERIC_SPEAKER_LABELS: tuple[str, ...] = (
    "？？？", "???", "？", "？？", "全員", "一同", "二人", "三人", "男の子", "女の子",
    "男", "女", "男性", "女性", "少年", "少女", "青年", "老人", "母", "父", "母親",
    "父親", "兄", "姉", "弟", "妹", "モブ", "群衆", "村人", "町人", "店員", "店主",
    "兵士", "衛兵", "騎士", "医者", "看護師", "教師", "先生", "生徒", "学生", "客",
    "通行人", "アナウンス", "ナレーション", "ナレーター", "システム", "声", "謎の声",
    "男の声", "女の声", "男子生徒", "女子生徒", "男子", "女子", "子供", "その他", "不明",
    "なし", "一般人", "住民", "記者", "司会", "神父", "シスター", "メイド", "執事",
    "運転手", "警官", "刑事", "部下", "社員", "上司", "同僚", "女将", "主人", "奥さん",
    "おばさん", "おじさん", "おじいさん", "おばあさん", "男たち", "女たち", "人々",
    "観客", "生徒たち", "子供たち",
)  # fmt: skip


def gol_speaker_hash(label: str) -> str:
    """Speaker hash used by gol for a display name."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()[:32].upper()


def default_generic_speaker_ids() -> frozenset[str]:
    return frozenset(gol_speaker_hash(label) for label in GENERIC_SPEAKER_LABELS)


def speakers_in_many_games(speakers_csv: Path, *, min_games: int) -> frozenset[str]:
    """Speaker hashes appearing in ``min_games`` or more games.

    ``speakers_csv`` rows are ``<game_id>/<speaker>,<count>,<hours>`` (the survey's
    ``gol_speakers.csv``). Hashes shared by many games are generic labels in practice.
    """
    games: dict[str, set[str]] = defaultdict(set)
    with speakers_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if not row or "/" not in row[0]:
                continue
            game, speaker = row[0].split("/", 1)
            games[speaker].add(game)
    return frozenset(s for s, g in games.items() if len(g) >= min_games)


_PART_RE = re.compile(r"_part\d+$")


def game_id_of(tar_name: str) -> str:
    stem = Path(tar_name).name.removesuffix(".tar")
    return _PART_RE.sub("", stem)


# --------------------------------------------------------------------------- tar scanning


@dataclass(frozen=True)
class TarMember:
    name: str
    offset: int  # offset of the member's data
    size: int


def _pax_records(data: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    pos = 0
    while pos < len(data):
        space = data.find(b" ", pos)
        if space < 0:
            break
        try:
            length = int(data[pos:space])
        except ValueError:
            break
        if length <= 0:
            break
        record = data[space + 1 : pos + length - 1]  # drop trailing "\n"
        key, _, value = record.partition(b"=")
        out[key.decode("utf-8", "replace")] = value.decode("utf-8", "surrogateescape")
        pos += length
    return out


class _Window:
    """Reads ``[off, off + n)`` through a small read-ahead window."""

    def __init__(self, fetcher: RangeFetcher, url: str, size: int, probe: int) -> None:
        self.fetcher, self.url, self.size, self.probe = fetcher, url, size, probe
        self.start = 0
        self.data = b""

    def read(self, off: int, n: int) -> bytes:
        end = off + n
        if not (self.start <= off and end <= self.start + len(self.data)):
            fetch_end = min(self.size, max(end, off + self.probe))
            self.data = self.fetcher.fetch(self.url, off, fetch_end)
            self.start = off
        return self.data[off - self.start : end - self.start]


def _padded(size: int) -> int:
    return (size + BLOCK - 1) // BLOCK * BLOCK


@dataclass
class _Walk:
    members: list[TarMember]
    end: int  # offset where the walk stopped (a header with no pending PAX state)
    finished: bool  # reached the end-of-archive marker / end of file


def _walk(
    fetcher: RangeFetcher,
    url: str,
    size: int,
    start: int,
    stop: int,
    *,
    probe: int,
    max_members: int | None = None,
) -> Iterator[TarMember | _Walk]:
    """Walk headers from ``start``; stop at the first header offset >= ``stop`` that is
    not preceded by pending PAX/GNU records. Yields members, then one :class:`_Walk`
    (with an empty member list) describing where it stopped."""
    window = _Window(fetcher, url, size, probe)
    off = start
    pending: dict[str, str] = {}
    count = 0
    while off + BLOCK <= size:
        if off >= stop and not pending:
            yield _Walk([], off, False)
            return
        header = window.read(off, BLOCK)
        if header == b"\0" * BLOCK:
            break
        try:
            info = tarfile.TarInfo.frombuf(header, "utf-8", "surrogateescape")
        except tarfile.HeaderError as error:
            raise SourceError(f"bad tar header at offset {off} in {url}: {error}") from error
        data_off = off + BLOCK
        if info.type in (tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE):
            records = _pax_records(window.read(data_off, info.size))
            if info.type != tarfile.XGLTYPE:
                pending.update(records)
        elif info.type in (tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK):
            raw = window.read(data_off, info.size).rstrip(b"\0")
            if info.type == tarfile.GNUTYPE_LONGNAME:
                pending["path"] = raw.decode("utf-8", "surrogateescape")
        else:
            name = pending.get("path", info.name)
            member_size = int(pending.get("size", info.size))
            pending = {}
            if info.isreg():
                yield TarMember(name=name, offset=data_off, size=member_size)
                count += 1
                if max_members is not None and count >= max_members:
                    yield _Walk([], data_off + _padded(member_size), False)
                    return
            off = data_off + _padded(member_size)
            continue
        off = data_off + _padded(info.size)
    yield _Walk([], off, True)


def scan_tar_members(
    fetcher: RangeFetcher,
    url: str,
    size: int,
    *,
    probe: int = 3 * BLOCK,
    max_members: int | None = None,
) -> Iterator[TarMember]:
    """Walk the headers of an uncompressed tar with Range reads (no data bytes)."""
    for item in _walk(fetcher, url, size, 0, size + 1, probe=probe, max_members=max_members):
        if isinstance(item, TarMember):
            yield item


_USTAR_MAGICS = (b"ustar\x0000", b"ustar  \x00")


def _find_header(
    fetcher: RangeFetcher, url: str, size: int, start: int, limit: int, chunk: int
) -> int | None:
    """First 512-aligned offset in ``[start, start + limit)`` that holds a valid tar
    header (magic + checksum). Extended (PAX/GNU) headers are preferred, so the walk
    that starts there has the full metadata of its first member. A false positive
    inside member data is caught later by the boundary check in the stitcher."""
    pos = start
    end = min(size, start + limit)
    first_regular: int | None = None
    while pos < end:
        data = fetcher.fetch(url, pos, min(end, pos + chunk))
        for rel in range(0, len(data) - BLOCK + 1, BLOCK):
            block = data[rel : rel + BLOCK]
            if block[257:265] not in _USTAR_MAGICS:
                continue
            try:
                info = tarfile.TarInfo.frombuf(block, "utf-8", "surrogateescape")
            except tarfile.HeaderError:
                continue
            if info.type in (tarfile.XHDTYPE, tarfile.GNUTYPE_LONGNAME):
                return pos + rel
            if first_regular is None and info.isreg():
                first_regular = pos + rel
        if first_regular is not None:
            return first_regular
        pos += len(data)
        if not data:
            break
    return first_regular


def scan_tar_members_parallel(
    fetcher: RangeFetcher,
    url: str,
    size: int,
    *,
    workers: int = 16,
    min_region_bytes: int = 256 << 20,
    probe_bytes: int = 8 << 20,
    probe_chunk: int = 1 << 20,
    probe: int = 3 * BLOCK,
) -> list[TarMember]:
    """Header scan split into byte regions walked concurrently.

    The tar is cut into regions; in each region the first valid header (found by
    reading up to ``probe_bytes``) becomes a boundary. Every region is walked in
    parallel up to the next boundary. The results are then stitched in order: a
    region is accepted only if the previous walk ended exactly on its boundary (and
    with no pending PAX state); otherwise the walk continues sequentially from where
    the previous one really ended. The result is therefore identical to
    :func:`scan_tar_members`; a bogus boundary only costs time.
    """
    from concurrent.futures import ThreadPoolExecutor

    n_regions = max(1, min(4 * workers, size // max(BLOCK, min_region_bytes)))
    if n_regions <= 1 or workers <= 1:
        return list(scan_tar_members(fetcher, url, size, probe=probe))
    step = (size // n_regions) // BLOCK * BLOCK
    starts = [i * step for i in range(1, n_regions)]

    def boundary(start: int) -> int | None:
        return _find_header(fetcher, url, size, start, probe_bytes, probe_chunk)

    def run(start: int, stop: int) -> tuple[list[TarMember], _Walk]:
        members: list[TarMember] = []
        tail = _Walk([], start, True)
        for item in _walk(fetcher, url, size, start, stop, probe=probe):
            if isinstance(item, TarMember):
                members.append(item)
            else:
                tail = item
        return members, tail

    with ThreadPoolExecutor(max_workers=workers) as pool:
        found = list(pool.map(boundary, starts))
        bounds = sorted({0} | {b for b in found if b is not None})
        stops = bounds[1:] + [size + 1]
        results = list(pool.map(run, bounds, stops))

    members: list[TarMember] = []
    i = 0
    while i < len(bounds):
        part, tail = results[i]
        members.extend(part)
        if tail.finished:
            return members
        nxt = i + 1
        if nxt < len(bounds) and tail.end == bounds[nxt]:
            i = nxt
            continue
        # Boundary was bogus (or skipped over): continue sequentially from the real
        # position until we meet a later boundary exactly.
        later = [j for j in range(nxt, len(bounds)) if bounds[j] >= tail.end]
        target = later[0] if later else None
        stop_at = bounds[target] if target is not None else size + 1
        part, tail = run(tail.end, stop_at)
        members.extend(part)
        if tail.finished or target is None:
            return members
        while target is not None and tail.end != bounds[target]:
            later = [j for j in range(target + 1, len(bounds)) if bounds[j] >= tail.end]
            target = later[0] if later else None
            part, tail = run(tail.end, bounds[target] if target is not None else size + 1)
            members.extend(part)
            if tail.finished:
                return members
        if target is None:
            return members
        i = target
    return members


# --------------------------------------------------------------------------- index


@dataclass
class GolTarIndex:
    """Offset index of one tar plus its ``index.json`` entries."""

    tar_name: str
    tar_size: int
    members: dict[str, tuple[int, int]]  # name -> (data offset, size)
    entries: list[dict[str, Any]]  # raw index.json rows
    version: int = INDEX_VERSION
    scan_requests: int = 0
    scan_bytes: int = 0

    @property
    def game_id(self) -> str:
        return game_id_of(self.tar_name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "tar_name": self.tar_name,
            "tar_size": self.tar_size,
            "scan_requests": self.scan_requests,
            "scan_bytes": self.scan_bytes,
            "members": [[k, v[0], v[1]] for k, v in self.members.items()],
            "entries": self.entries,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GolTarIndex:
        if data.get("version") != INDEX_VERSION:
            raise SourceError(f"unsupported gol index version {data.get('version')}")
        return cls(
            tar_name=data["tar_name"],
            tar_size=int(data["tar_size"]),
            members={str(n): (int(o), int(s)) for n, o, s in data["members"]},
            entries=list(data["entries"]),
            scan_requests=int(data.get("scan_requests", 0)),
            scan_bytes=int(data.get("scan_bytes", 0)),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False).encode("utf-8")
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(gzip.compress(payload) if path.suffix == ".gz" else payload)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> GolTarIndex:
        raw = path.read_bytes()
        if path.suffix == ".gz":
            raw = gzip.decompress(raw)
        return cls.from_dict(json.loads(raw))


def build_tar_index(
    fetcher: RangeFetcher,
    url: str,
    *,
    tar_name: str,
    max_members: int | None = None,
    workers: int = 1,
    region_bytes: int = 256 << 20,
) -> GolTarIndex:
    """Scan the tar headers and read ``index.json`` (Range requests only).

    ``workers > 1`` uses :func:`scan_tar_members_parallel` (same result, regions of the
    tar walked concurrently; measured ~0.7 s per request on large tars).
    """
    req0, bytes0 = fetcher.stats.requests, fetcher.stats.bytes
    size = fetcher.size(url)
    members: dict[str, tuple[int, int]] = {}
    entries: list[dict[str, Any]] = []
    scanned: Iterable[TarMember]
    if workers > 1 and max_members is None:
        scanned = scan_tar_members_parallel(
            fetcher, url, size, workers=workers, min_region_bytes=region_bytes
        )
    else:
        scanned = scan_tar_members(fetcher, url, size, max_members=max_members)
    for member in scanned:
        if member.name.lstrip("./") == "index.json":
            body = fetcher.fetch(url, member.offset, member.offset + member.size)
            parsed = json.loads(body.decode("utf-8"))
            if not isinstance(parsed, list):
                raise SourceError(f"{tar_name}: index.json is not a list")
            entries.extend(parsed)
        else:
            members[member.name.removeprefix("./")] = (member.offset, member.size)
    return GolTarIndex(
        tar_name=tar_name,
        tar_size=size,
        members=members,
        entries=entries,
        scan_requests=fetcher.stats.requests - req0,
        scan_bytes=fetcher.stats.bytes - bytes0,
    )


class GolIndexCache:
    """``<dir>/<tar_name>.index.json.gz``, built on first use."""

    def __init__(
        self,
        index_dir: Path | str,
        *,
        fetcher: RangeFetcher,
        url_for: Callable[[str], str],
        suffix: str = ".index.json.gz",
        scan_workers: int = 16,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.scan_workers = scan_workers
        self.fetcher = fetcher
        self.url_for = url_for
        self.suffix = suffix
        self._memo: dict[str, GolTarIndex] = {}

    def path_for(self, tar_name: str) -> Path:
        return self.index_dir / f"{tar_name}{self.suffix}"

    def get(self, tar_name: str) -> GolTarIndex:
        if tar_name in self._memo:
            return self._memo[tar_name]
        path = self.path_for(tar_name)
        if path.exists():
            index = GolTarIndex.load(path)
        else:
            logger.info(f"building gol offset index for {tar_name}")
            index = build_tar_index(
                self.fetcher, self.url_for(tar_name), tar_name=tar_name, workers=self.scan_workers
            )
            index.save(path)
            logger.info(
                f"{tar_name}: {len(index.members)} members, {len(index.entries)} index rows, "
                f"{index.scan_requests} requests / {index.scan_bytes / 1e6:.2f} MB"
            )
        self._memo[tar_name] = index
        return index


# --------------------------------------------------------------------------- selection


@dataclass
class GolEntry:
    game_id: str
    speaker: str
    file_path: str
    text: str
    duration: float
    member: str  # "<speaker>/<file_path>"
    tar_name: str | None = None
    offset: int = 0
    size: int = 0


@dataclass
class SpeakerSelection:
    """Which speakers / how much of each speaker to take.

    Attributes:
        min_seconds: Drop speakers (game_id/speaker) with less indexed audio.
        max_seconds_per_speaker: Cap per speaker; entries are taken in ``order`` until
            the cap is reached (``None`` = no cap).
        exclude_generic: Drop generic labels (``？？？`` ...). When False they are kept
            and flagged with ``is_generic_speaker=True``.
        extra_generic_ids: More hashes to treat as generic (e.g. from
            :func:`speakers_in_many_games`).
        speakers: Allowlist of ``"<game_id>/<speaker>"`` keys or bare speaker hashes.
        exclude_speakers: Denylist with the same key forms.
        order: ``"tar"`` (tar order, contiguous = fewest requests) or ``"shuffle"``
            (seeded, more diverse when capped).
        seed: Seed for ``order="shuffle"``.
    """

    min_seconds: float = 0.0
    max_seconds_per_speaker: float | None = None
    exclude_generic: bool = True
    extra_generic_ids: frozenset[str] = frozenset()
    speakers: frozenset[str] | None = None
    exclude_speakers: frozenset[str] = frozenset()
    order: str = "tar"
    seed: int = 0
    generic_ids: frozenset[str] = field(default_factory=default_generic_speaker_ids)

    def is_generic(self, speaker: str) -> bool:
        return speaker in self.generic_ids or speaker in self.extra_generic_ids

    def _listed(self, keys: frozenset[str], game: str, speaker: str) -> bool:
        return f"{game}/{speaker}" in keys or speaker in keys

    def select(self, entries: list[GolEntry]) -> list[GolEntry]:
        by_speaker: dict[str, list[GolEntry]] = defaultdict(list)
        for entry in entries:
            by_speaker[entry.speaker].append(entry)
        chosen: list[GolEntry] = []
        for speaker, items in by_speaker.items():
            game = items[0].game_id
            if self.exclude_generic and self.is_generic(speaker):
                continue
            if self.speakers is not None and not self._listed(self.speakers, game, speaker):
                continue
            if self._listed(self.exclude_speakers, game, speaker):
                continue
            if sum(e.duration for e in items) < self.min_seconds:
                continue
            ordered = list(items)
            if self.order == "shuffle":
                # Sort first so the result does not depend on the row order of the
                # index (tar index.json and metadata.tsv list the same rows differently).
                ordered.sort(key=lambda e: e.member)
                random.Random(f"{self.seed}:{game}/{speaker}").shuffle(ordered)
            elif self.order != "tar":
                raise ValueError(f"unknown order {self.order!r}")
            if self.max_seconds_per_speaker is not None:
                taken: list[GolEntry] = []
                total = 0.0
                for entry in ordered:
                    if total >= self.max_seconds_per_speaker:
                        break
                    taken.append(entry)
                    total += entry.duration
                ordered = taken
            chosen.extend(ordered)
        # Yield in tar order so neighbouring members share Range requests.
        chosen.sort(key=lambda e: (e.tar_name or "~", e.offset, e.member))
        return chosen

    def to_mapping(self) -> dict[str, Any]:
        """JSON-friendly form (inverse of :func:`selection_from_mapping`)."""
        return {
            "min_seconds": self.min_seconds,
            "max_seconds_per_speaker": self.max_seconds_per_speaker,
            "exclude_generic": self.exclude_generic,
            "extra_generic_ids": sorted(self.extra_generic_ids),
            "speakers": None if self.speakers is None else sorted(self.speakers),
            "exclude_speakers": sorted(self.exclude_speakers),
            "order": self.order,
            "seed": self.seed,
        }


def selection_from_mapping(data: Mapping[str, Any] | SpeakerSelection | None) -> SpeakerSelection:
    """:class:`SpeakerSelection` from a config / plan mapping (lists become frozensets)."""
    if data is None:
        return SpeakerSelection()
    if isinstance(data, SpeakerSelection):
        return data
    known = {
        "min_seconds",
        "max_seconds_per_speaker",
        "exclude_generic",
        "extra_generic_ids",
        "speakers",
        "exclude_speakers",
        "order",
        "seed",
    }
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown speaker selection keys: {unknown}")
    cap = data.get("max_seconds_per_speaker")
    speakers = data.get("speakers")
    return SpeakerSelection(
        min_seconds=float(data.get("min_seconds", 0.0)),
        max_seconds_per_speaker=None if cap is None else float(cap),
        exclude_generic=bool(data.get("exclude_generic", True)),
        extra_generic_ids=frozenset(str(x) for x in data.get("extra_generic_ids") or ()),
        speakers=None if speakers is None else frozenset(str(x) for x in speakers),
        exclude_speakers=frozenset(str(x) for x in data.get("exclude_speakers") or ()),
        order=str(data.get("order", "tar")),
        seed=int(data.get("seed", 0)),
    )


# --------------------------------------------------------------------------- source


def _plan_runs(entries: list[GolEntry], max_bytes: int, max_gap: int) -> list[list[GolEntry]]:
    runs: list[list[GolEntry]] = []
    for entry in entries:
        if runs:
            run = runs[-1]
            last, first = run[-1], run[0]
            if (
                entry.tar_name == last.tar_name
                and 0 <= entry.offset - (last.offset + last.size) <= max_gap
                and entry.offset + entry.size - first.offset <= max_bytes
            ):
                run.append(entry)
                continue
        runs.append([entry])
    return runs


class GolSource:
    """Adapter for midralab/gol-dataset. One shard = one game (all its part tars)."""

    name = "gol"

    def __init__(
        self,
        index_dir: Path | str,
        *,
        fetcher: RangeFetcher | None = None,
        tar_names: list[str] | None = None,
        list_tars: Callable[[], list[str]] | None = None,
        url_for: Callable[[str], str] | None = None,
        repo_id: str = GOL_REPO,
        revision: str = "main",
        selection: SpeakerSelection | None = None,
        accounting: AccountingOptions | None = None,
        max_request_bytes: int = 64 << 20,
        max_gap_bytes: int = 4 << 10,
        scan_workers: int = 16,
    ) -> None:
        self.fetcher: RangeFetcher = fetcher if fetcher is not None else HttpRangeFetcher()
        self.repo_id = repo_id
        self.revision = revision
        self._url_for = url_for or (
            lambda name: hf_resolve_url(self.repo_id, name, revision=self.revision)
        )
        self._tar_names = sorted(tar_names) if tar_names is not None else None
        self._list_tars = list_tars
        self.cache = GolIndexCache(
            index_dir, fetcher=self.fetcher, url_for=self._url_for, scan_workers=scan_workers
        )
        self.selection = selection or SpeakerSelection()
        self.accounting = accounting or AccountingOptions()
        self.max_request_bytes = max_request_bytes
        self.max_gap_bytes = max_gap_bytes
        self.reports: dict[str, ShardReport] = {}

    # -- shards -------------------------------------------------------------------
    def tar_names(self) -> list[str]:
        if self._tar_names is None:
            lister = self._list_tars or self._list_hf_tars
            self._tar_names = sorted(lister())
        return self._tar_names

    def _list_hf_tars(self) -> list[str]:
        from huggingface_hub import HfApi

        files = HfApi().list_repo_files(self.repo_id, repo_type="dataset", revision=self.revision)
        return [f for f in files if f.endswith(".tar") and "/" not in f]

    def tars_of(self, game_id: str) -> list[str]:
        tars = [t for t in self.tar_names() if game_id_of(t) == game_id]
        if not tars:
            raise SourceError(f"no tar for gol game {game_id}")
        return tars

    def list_shards(self) -> list[str]:
        return sorted({game_id_of(t) for t in self.tar_names()})

    def index(self, game_id: str) -> list[GolTarIndex]:
        return [self.cache.get(t) for t in self.tars_of(game_id)]

    # -- entries ------------------------------------------------------------------
    def entries(self, game_id: str) -> tuple[list[GolEntry], list[str]]:
        """All index.json rows of the game, resolved to members, and orphan members."""
        indexes = self.index(game_id)
        located: dict[str, tuple[str, int, int]] = {}
        for idx in indexes:
            for name, (off, size) in idx.members.items():
                located[name] = (idx.tar_name, off, size)
        seen: set[str] = set()
        out: list[GolEntry] = []
        for idx in indexes:
            for row in idx.entries:
                speaker = str(row.get("Speaker", ""))
                file_path = str(row.get("FilePath", ""))
                member = f"{speaker}/{file_path}" if "/" not in file_path else file_path
                if member in seen:  # split games may repeat rows in every part
                    continue
                seen.add(member)
                entry = GolEntry(
                    game_id=game_id,
                    speaker=speaker,
                    file_path=file_path,
                    text=str(row.get("Text") or ""),
                    duration=float(row.get("Duration") or 0.0),
                    member=member,
                )
                if member in located:
                    entry.tar_name, entry.offset, entry.size = located[member]
                out.append(entry)
        orphans = sorted(set(located) - seen)
        return out, orphans

    # -- iteration ----------------------------------------------------------------
    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None, start: int = 0
    ) -> Iterator[RawUtterance]:
        shards = [shard] if shard is not None else self.list_shards()
        remaining = limit
        for game in shards:
            for utt in self._iter_game(game, limit=remaining, start=start):
                yield utt
                if remaining is not None:
                    remaining -= 1
            if remaining is not None and remaining <= 0:
                return

    def _iter_game(self, game: str, *, limit: int | None, start: int) -> Iterator[RawUtterance]:
        entries, orphans = self.entries(game)
        selected = self.selection.select(entries)
        acc = ShardAccounting(self.name, game)
        for entry in selected:
            acc.expect(entry.duration)
        if orphans:
            acc.note(f"{len(orphans)} tar members not in index.json (e.g. {orphans[:3]})")
        positions = {id(e): i for i, e in enumerate(selected)}
        todo = selected[start:]
        truncated = limit is not None and len(todo) > limit
        if limit is not None:
            todo = todo[:limit]
        present = [e for e in todo if e.tar_name is not None]
        for entry in todo:
            if entry.tar_name is None:
                acc.miss("member_not_in_tar", entry.duration, detail=entry.member)
        for run in _plan_runs(present, self.max_request_bytes, self.max_gap_bytes):
            first, last = run[0], run[-1]
            assert first.tar_name is not None
            blob = self.fetcher.fetch(
                self._url_for(first.tar_name), first.offset, last.offset + last.size
            )
            for entry in run:
                rel = entry.offset - first.offset
                try:
                    audio, rate = decode_audio(blob[rel : rel + entry.size])
                except SourceError:
                    acc.miss("decode_error", entry.duration, detail=entry.member)
                    continue
                utt = RawUtterance(
                    source=self.name,
                    utt_id=f"gol:{game}:{entry.member}",
                    speaker_key=f"gol/{game}/{entry.speaker}",
                    audio=audio,
                    sample_rate=rate,
                    text=entry.text,
                    text_source="script",
                    meta={
                        "game_id": game,
                        "speaker_hash": entry.speaker,
                        "file_path": entry.file_path,
                        "index_duration": entry.duration,
                        "tar": entry.tar_name,
                        SHARD_POSITION_KEY: positions[id(entry)],
                    },
                    is_generic_speaker=self.selection.is_generic(entry.speaker),
                )
                acc.extracted(utt.duration)
                yield utt
        # `start` and meta["shard_position"] both count *selected* entries, so resume
        # positions stay right even when some members are missing.
        self.reports[game] = self.accounting.finalize(acc, partial=truncated or start > 0)


def local_gol_source(tar_dir: Path | str, index_dir: Path | str, **kwargs: Any) -> GolSource:
    """GolSource over tars already downloaded into ``tar_dir`` (e.g. with ``hf download``).

    On hosts with a fast link, downloading whole tars and reading them locally is much
    faster than thousands of HTTP range requests (2026-12-16: ~2 min per tar over HTTP).
    Usable as a pipeline source target: ``hojo_jp.data.sources.gol:local_gol_source``.
    ``selection`` and ``accounting`` may be mappings (config / plan form, see
    :func:`selection_from_mapping` and :meth:`AccountingOptions.of`).
    """
    root = Path(tar_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"gol tar dir not found: {root}")
    names = sorted(p.name for p in root.glob("*.tar"))
    if "selection" in kwargs:
        kwargs["selection"] = selection_from_mapping(kwargs["selection"])
    if kwargs.get("accounting") is not None:
        kwargs["accounting"] = AccountingOptions.of(kwargs["accounting"])
    return GolSource(
        index_dir,
        fetcher=LocalFetcher(),
        tar_names=names,
        url_for=lambda name: str(root / name),
        **kwargs,
    )


# --------------------------------------------------------------------------- ingest plan

PLAN_VERSION = 1
#: Bytes of PCM32 44.1 kHz mono WAV per hour (fallback when a tar size is unknown).
BYTES_PER_HOUR = 635_000_000

#: ``(game_id, speaker) -> [(member, duration seconds), ...]`` read from metadata.tsv.
MetadataGroups = dict[tuple[str, str], list[tuple[str, float]]]


def read_metadata_groups(path: Path | str) -> MetadataGroups:
    """Group the rows of gol ``metadata.tsv`` by ``(game_id, speaker)``.

    Columns: ``game_id, speaker, text, file_path, duration`` with ``file_path`` =
    ``<game>/<speaker>/<file>``. Text may contain newlines inside quotes, so the csv
    module (not ``str.split``) is required. Only the member name (``<speaker>/<file>``,
    the same key :class:`GolSource` builds from a tar's ``index.json``) and the duration
    are kept.
    """
    csv.field_size_limit(1 << 30)
    groups: MetadataGroups = defaultdict(list)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        col = {name: i for i, name in enumerate(header)}
        for name in ("game_id", "speaker", "file_path", "duration"):
            if name not in col:
                raise SourceError(f"{path}: metadata column {name!r} missing (header {header})")
        gi, si, fi, di = col["game_id"], col["speaker"], col["file_path"], col["duration"]
        for row in reader:
            if len(row) != len(header):
                raise SourceError(f"{path}: malformed row {row[:2]}")
            game, speaker, file_path = row[gi], row[si], row[fi]
            prefix = f"{game}/"
            member = file_path[len(prefix) :] if file_path.startswith(prefix) else file_path
            if "/" not in member:
                member = f"{speaker}/{member}"
            try:
                duration = float(row[di] or 0.0)
            except ValueError:
                duration = 0.0
            groups[(game, speaker)].append((member, duration))
    return dict(groups)


def speakers_in_many_games_from_groups(
    groups: Iterable[tuple[str, str]], *, min_games: int
) -> frozenset[str]:
    """Speaker hashes found in ``min_games`` or more games (generic labels in practice)."""
    games: dict[str, set[str]] = defaultdict(set)
    for game, speaker in groups:
        games[speaker].add(game)
    return frozenset(s for s, g in games.items() if len(g) >= min_games)


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_ingest_plan(
    groups: MetadataGroups,
    tar_sizes: Mapping[str, int],
    *,
    num_machines: int,
    target_input_hours: float = 590.0,
    min_speaker_seconds: float = 1800.0,
    max_seconds_per_speaker: float = 900.0,
    many_games_min: int = 10,
    seed: int = 0,
    num_heldout: int = 5,
    heldout_min_speakers: int = 10,
    shard_size: int = 500,
    shard_stride: int = 100,
    revision: str | None = None,
) -> dict[str, Any]:
    """Deterministic plan of which gol games to ingest and which machine takes each.

    * Speakers are ``game_id/speaker``: ``min_speaker_seconds`` or more, at most
      ``max_seconds_per_speaker`` each (seeded shuffle), generic labels and hashes seen
      in ``many_games_min`` or more games excluded (:class:`SpeakerSelection`; the same
      selection is applied again to each tar's ``index.json`` at ingest time).
    * ``num_heldout`` games with at least ``heldout_min_speakers`` selected speakers are
      set aside for evaluation (picked by a seeded hash, never ingested here).
    * The remaining games are ranked by selected hours per downloaded byte (fewest tar
      bytes for the target) and taken until ``target_input_hours`` of selected input.
    * Games go to ``num_machines`` machines by longest-processing-time-first on the
      selected hours (balanced work). Each machine starts with its smallest tar so its
      GPU starts early, then follows the ranking.
    * ``shard_base = rank * shard_stride`` gives every game its own range of output
      shard ids, unique over all machines (outputs can be merged without renaming).

    ``tar_sizes`` maps tar file names (``<game>.tar`` / ``<game>_partN.tar``) to bytes.
    Games without a tar (or tars without metadata) are left out and counted.
    """
    if num_machines < 1:
        raise ValueError("num_machines must be >= 1")
    tars_of: dict[str, list[str]] = defaultdict(list)
    for name in sorted(tar_sizes):
        tars_of[game_id_of(name)].append(name)
    many = speakers_in_many_games_from_groups(groups, min_games=many_games_min)
    selection = SpeakerSelection(
        min_seconds=min_speaker_seconds,
        max_seconds_per_speaker=max_seconds_per_speaker,
        exclude_generic=True,
        extra_generic_ids=many,
        order="shuffle",
        seed=seed,
    )
    by_game: dict[str, list[tuple[str, list[tuple[str, float]]]]] = defaultdict(list)
    for (game, speaker), rows in groups.items():
        by_game[game].append((speaker, rows))

    games: list[dict[str, Any]] = []
    no_tar: list[str] = []
    all_speakers = 0
    all_seconds = 0.0
    for game in sorted(by_game):
        total = sum(d for _, rows in by_game[game] for _, d in rows)
        all_seconds += total
        all_speakers += len(by_game[game])
        if game not in tars_of:
            no_tar.append(game)
            continue
        entries = [
            GolEntry(game, speaker, member.split("/", 1)[-1], "", duration, member)
            for speaker, rows in by_game[game]
            for member, duration in rows
        ]
        chosen = selection.select(entries)
        sel_seconds = sum(e.duration for e in chosen)
        tar_bytes = sum(int(tar_sizes[t]) for t in tars_of[game])
        games.append(
            {
                "game_id": game,
                "tars": tars_of[game],
                "tar_bytes": tar_bytes,
                "total_seconds": round(total, 3),
                "selected_seconds": round(sel_seconds, 3),
                "selected_count": len(chosen),
                "speakers": len({e.speaker for e in chosen}),
            }
        )
    no_metadata = sorted(set(tars_of) - set(by_game))

    eligible = [g for g in games if g["selected_count"] > 0]
    heldout_pool = sorted(
        (g for g in eligible if g["speakers"] >= heldout_min_speakers),
        key=lambda g: (_stable_hash(f"heldout:{seed}:{g['game_id']}"), g["game_id"]),
    )
    heldout = heldout_pool[:num_heldout]
    held_ids = {g["game_id"] for g in heldout}
    ranked = sorted(
        (g for g in eligible if g["game_id"] not in held_ids),
        key=lambda g: (-g["selected_seconds"] / max(1, g["tar_bytes"]), g["game_id"]),
    )
    target = target_input_hours * 3600.0
    chosen_games: list[dict[str, Any]] = []
    acc = 0.0
    for g in ranked:
        if acc >= target:
            break
        chosen_games.append(g)
        acc += g["selected_seconds"]
    for rank, g in enumerate(chosen_games):
        g["rank"] = rank
        g["shard_base"] = rank * shard_stride
        need = -(-g["selected_count"] // shard_size)
        if need > shard_stride:
            raise ValueError(
                f"game {g['game_id']} needs {need} shards of {shard_size} > shard_stride "
                f"{shard_stride}; raise shard_stride or shard_size"
            )

    loads = [0.0] * num_machines
    members: list[list[dict[str, Any]]] = [[] for _ in range(num_machines)]
    for g in sorted(chosen_games, key=lambda g: (-g["selected_seconds"], g["game_id"])):
        m = min(range(num_machines), key=lambda i: (loads[i], i))
        g["machine"] = m
        members[m].append(g)
        loads[m] += g["selected_seconds"]
    machines = []
    for m, items in enumerate(members):
        items.sort(key=lambda g: g["rank"])
        if items:
            first = min(items, key=lambda g: (g["tar_bytes"], g["rank"]))
            items.remove(first)
            items.insert(0, first)
        machines.append(
            {
                "index": m,
                "games": [g["game_id"] for g in items],
                "selected_hours": round(sum(g["selected_seconds"] for g in items) / 3600, 3),
                "selected_count": sum(g["selected_count"] for g in items),
                "speakers": sum(g["speakers"] for g in items),
                "tar_gb": round(sum(g["tar_bytes"] for g in items) / 1e9, 3),
            }
        )
    plan: dict[str, Any] = {
        "version": PLAN_VERSION,
        "repo_id": GOL_REPO,
        "revision": revision,
        "params": {
            "num_machines": num_machines,
            "target_input_hours": target_input_hours,
            "min_speaker_seconds": min_speaker_seconds,
            "max_seconds_per_speaker": max_seconds_per_speaker,
            "many_games_min": many_games_min,
            "seed": seed,
            "num_heldout": num_heldout,
            "heldout_min_speakers": heldout_min_speakers,
            "shard_size": shard_size,
            "shard_stride": shard_stride,
        },
        "selection": selection.to_mapping(),
        "totals": {
            "metadata_games": len(by_game),
            "metadata_speakers": all_speakers,
            "metadata_hours": round(all_seconds / 3600, 3),
            "eligible_games": len(eligible),
            "eligible_hours": round(sum(g["selected_seconds"] for g in eligible) / 3600, 3),
            "eligible_speakers": sum(g["speakers"] for g in eligible),
            "games_without_tar": no_tar,
            "tars_without_metadata": no_metadata,
            "many_games_hashes": len(many),
            "games": len(chosen_games),
            "speakers": sum(g["speakers"] for g in chosen_games),
            "selected_count": sum(g["selected_count"] for g in chosen_games),
            "selected_hours": round(acc / 3600, 3),
            "game_hours": round(sum(g["total_seconds"] for g in chosen_games) / 3600, 3),
            "tar_gb": round(sum(g["tar_bytes"] for g in chosen_games) / 1e9, 3),
        },
        "heldout": [
            {k: g[k] for k in ("game_id", "tars", "tar_bytes", "selected_seconds", "speakers")}
            for g in heldout
        ],
        "machines": machines,
        "games": chosen_games,
    }
    canon = json.dumps(plan, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    plan["plan_id"] = _stable_hash(canon)[:16]
    return plan


def machine_games(plan: Mapping[str, Any], machine: int) -> list[dict[str, Any]]:
    """The games of ``machine`` in processing order."""
    machines = plan["machines"]
    if not 0 <= machine < len(machines):
        raise ValueError(f"machine {machine} not in plan with {len(machines)} machines")
    by_id = {g["game_id"]: g for g in plan["games"]}
    return [by_id[g] for g in machines[machine]["games"]]


def main(argv: list[str] | None = None) -> None:
    """Build offset indexes: ``python -m hojo_jp.data.sources.gol INDEX_DIR [TAR ...]``."""
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("index_dir", type=Path)
    parser.add_argument("tars", nargs="*", help="tar names (default: all tars of the repo)")
    parser.add_argument("--workers", type=int, default=4, help="tars indexed at once")
    parser.add_argument("--scan-workers", type=int, default=16, help="regions per tar")
    args = parser.parse_args(argv)
    source = GolSource(args.index_dir, tar_names=args.tars or None, scan_workers=args.scan_workers)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index in pool.map(source.cache.get, source.tar_names()):
            print(f"{index.tar_name}\t{len(index.members)}\t{len(index.entries)}")


if __name__ == "__main__":
    main()
