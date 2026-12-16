"""Sequential tar-stream adapters: WebDataset (Emilia) and tar + tsv (Common Voice, FLEURS).

The whole tar is streamed once (``fetcher.open_stream``) and never written to disk.
Selection by metadata (``select``) avoids decoding unselected audio, but the bytes are
still transferred: tar streams cannot be range-skipped without an offset index.

Resume (``start``) counts positions in the shard's *selection order*: every selected
entry gets the next position, including entries that end up missing (no audio,
decode error). Yielded utterances carry it as ``meta[SHARD_POSITION_KEY]``, so
``start=k`` resumes exactly at the entry that had position ``k``. Skipped entries are
not decoded (but tar bytes are still streamed).
"""

from __future__ import annotations

import csv
import io
import json
import posixpath
import tarfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import IO, Any

from hojo_jp.data.sources.accounting import AccountingOptions, ShardAccounting, ShardReport
from hojo_jp.data.sources.audio import decode_audio
from hojo_jp.data.sources.base import (
    SHARD_POSITION_KEY,
    RawUtterance,
    SelectSpec,
    SourceError,
    as_select,
)
from hojo_jp.data.sources.http import HttpRangeFetcher, RangeFetcher, hf_resolve_url

AUDIO_EXTS: frozenset[str] = frozenset({"mp3", "wav", "flac", "ogg", "opus"})
Select = Callable[[dict[str, Any]], bool]


# --------------------------------------------------------------------- tar helpers


@dataclass
class TarSample:
    """Members of a WebDataset sample: ``files[ext] = bytes``."""

    key: str
    files: dict[str, bytes] = field(default_factory=dict)


def _split_key(name: str) -> tuple[str, str]:
    """``"dir/abc.tar.json"`` -> ``("dir/abc", "tar.json")`` (key = up to the first dot)."""
    directory, base = posixpath.split(name)
    stem, _, ext = base.partition(".")
    return (posixpath.join(directory, stem) if directory else stem), ext.lower()


def iter_tar_members(stream: IO[bytes]) -> Iterator[tuple[str, bytes]]:
    """Yield ``(name, bytes)`` of regular files from a (possibly compressed) tar stream."""
    try:
        with tarfile.open(fileobj=stream, mode="r|*") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                yield member.name, handle.read()
    except tarfile.TarError as error:
        raise SourceError(f"broken tar stream: {error}") from error


def iter_webdataset(stream: IO[bytes]) -> Iterator[TarSample]:
    """Group consecutive tar members with the same key into samples."""
    current: TarSample | None = None
    for name, payload in iter_tar_members(stream):
        key, ext = _split_key(name)
        if current is None or key != current.key:
            if current is not None:
                yield current
            current = TarSample(key)
        current.files[ext] = payload
    if current is not None:
        yield current


def _hf_tars(repo_id: str, prefix: str, revision: str, suffix: str = ".tar") -> list[str]:
    from huggingface_hub import HfApi

    items = HfApi().list_repo_tree(
        repo_id, repo_type="dataset", path_in_repo=prefix, recursive=True, revision=revision
    )
    return sorted(i.path for i in items if i.path.endswith(suffix))


def _audio_ext(files: dict[str, bytes]) -> str | None:
    for ext in files:
        if ext.rsplit(".", 1)[-1] in AUDIO_EXTS:
            return ext
    return None


# --------------------------------------------------------------------- Emilia

EMILIA_SUBSETS: dict[str, str] = {
    "Emilia/JA": "emilia_ja",
    "Emilia-YODAS/JA": "emilia_yodas_ja",
    # Replay data for English / Chinese (docs/datasets/replay-en-zh.md). Emilia-YODAS is
    # CC BY 4.0; Emilia/EN and Emilia/ZH are CC BY-NC 4.0 (listed, not used).
    "Emilia-YODAS/EN": "emilia_yodas_en",
    "Emilia-YODAS/ZH": "emilia_yodas_zh",
    "Emilia/EN": "emilia_en",
    "Emilia/ZH": "emilia_zh",
}


class EmiliaSource:
    """amphion/Emilia-Dataset ``Emilia/JA`` or ``Emilia-YODAS/JA`` (WebDataset mp3+json).

    Shards are repo paths such as ``"Emilia/JA/JA-B000000.tar"``.
    ``select(meta_json) -> bool`` filters before decoding (e.g. a DNSMOS floor).

    ``language`` (default: from the subset name, ``Emilia-YODAS/EN`` -> ``en``) is written
    to ``meta["language"]``; the pipeline's text stage keys on it (no Mecari for en / zh).
    ``max_hours_per_shard`` stops reading a tar once the yielded audio reaches that many
    hours (the rest of the tar is not transferred): one EN tar holds about 68 h, so a
    replay set of ~50 h is taken as the head of several tars (more videos and speakers)
    instead of one whole tar. Such a shard is reported as partial.
    """

    def __init__(
        self,
        subset: str = "Emilia/JA",
        *,
        fetcher: RangeFetcher | None = None,
        repo_id: str = "amphion/Emilia-Dataset",
        revision: str = "main",
        shard_lister: Callable[[], list[str]] | None = None,
        select: SelectSpec = None,
        accounting: AccountingOptions | None = None,
        language: str | None = None,
        max_hours_per_shard: float | None = None,
    ) -> None:
        if subset not in EMILIA_SUBSETS:
            raise ValueError(f"subset must be one of {sorted(EMILIA_SUBSETS)}")
        self.subset = subset
        self.name = EMILIA_SUBSETS[subset]
        self.language = (language or subset.rsplit("/", 1)[-1]).lower()
        if max_hours_per_shard is not None and float(max_hours_per_shard) <= 0:
            raise ValueError("max_hours_per_shard must be > 0 or None")
        self.max_seconds_per_shard = (
            None if max_hours_per_shard is None else float(max_hours_per_shard) * 3600.0
        )
        self.repo_id = repo_id
        self.revision = revision
        self.fetcher: RangeFetcher = fetcher if fetcher is not None else HttpRangeFetcher()
        self._lister = shard_lister
        self.select: Select | None = as_select(select)
        self.accounting = AccountingOptions.of(accounting)
        self.reports: dict[str, ShardReport] = {}

    def list_shards(self) -> list[str]:
        if self._lister is not None:
            return sorted(self._lister())
        return _hf_tars(self.repo_id, self.subset, self.revision)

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
        acc = ShardAccounting(self.name, shard)
        url = hf_resolve_url(self.repo_id, shard, revision=self.revision)
        position = 0
        produced = 0
        produced_seconds = 0.0
        stopped = False
        if limit is not None and limit <= 0:
            return
        stream = self.fetcher.open_stream(url)
        try:
            for sample in iter_webdataset(stream):
                if "json" not in sample.files:
                    if _audio_ext(sample.files) is not None and position >= start:
                        acc.expect(0.0)
                        acc.miss("json_missing", 0.0, detail=sample.key)
                    continue
                try:
                    meta = json.loads(sample.files["json"].decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if position >= start:
                        acc.expect(0.0)
                        acc.miss("bad_json", 0.0, detail=sample.key)
                    continue
                if self.select is not None and not self.select(meta):
                    continue
                seconds = float(meta.get("duration") or 0.0)
                ext = _audio_ext(sample.files)
                index = position
                position += 1
                if index < start:
                    continue
                acc.expect(seconds)
                if ext is None:
                    acc.miss("audio_missing", seconds, detail=sample.key)
                    continue
                try:
                    audio, rate = decode_audio(sample.files[ext])
                except SourceError:
                    acc.miss("decode_error", seconds, detail=sample.key)
                    continue
                utt_id = str(meta.get("id") or posixpath.basename(sample.key))
                speaker = str(meta.get("speaker") or utt_id)
                utt = RawUtterance(
                    source=self.name,
                    utt_id=utt_id,
                    speaker_key=f"{self.name}/{speaker}",
                    audio=audio,
                    sample_rate=rate,
                    text=str(meta.get("text") or ""),
                    text_source="asr",
                    meta={
                        **meta,
                        "language": self.language,
                        "shard": shard,
                        SHARD_POSITION_KEY: index,
                    },
                )
                acc.extracted(utt.duration)
                yield utt
                produced += 1
                produced_seconds += utt.duration
                if limit is not None and produced >= limit:
                    stopped = True
                    break
                if (
                    self.max_seconds_per_shard is not None
                    and produced_seconds >= self.max_seconds_per_shard
                ):
                    stopped = True
                    break
        finally:
            stream.close()
        self.reports[shard] = self.accounting.finalize(acc, partial=stopped or start > 0)


# --------------------------------------------------------------------- tar + tsv


@dataclass
class TsvEntry:
    """One transcript row, matched to a tar member by ``file_name`` (basename)."""

    file_name: str
    utt_id: str
    speaker_key: str
    text: str
    meta: dict[str, Any]
    seconds: float = 0.0


TsvParser = Callable[[IO[str]], list[TsvEntry]]


class TarTsvSource:
    """Audio in tar(s) + a transcript tsv per split.

    Shards are split names, or with ``shard_by_tar=True`` one shard per tar named
    ``"<split>::<tar_path>"`` (in ``tar_paths(split)`` order), so several workers can
    read disjoint tars of one large split. The tsv is read once per split and cached.

    The tsv is read first; tar members are matched by basename. tsv rows absent from
    the tars are reported as ``not_in_tar`` (whole-split shards only: a per-tar shard
    cannot know which tar holds a row), audio members absent from the tsv as
    ``not_in_tsv``.

    ``select(row) -> bool`` (a callable or rules, see
    :func:`hojo_jp.data.sources.base.make_select`) sees the tsv row's meta plus
    ``text`` and ``seconds``. Unselected rows get no position, are not decoded even
    when found in a tar and are not reported as ``not_in_tar``.
    """

    SHARD_SEP = "::"

    def __init__(
        self,
        *,
        name: str,
        repo_id: str,
        splits: Sequence[str],
        tsv_path: Callable[[str], str],
        tar_paths: Callable[[str], list[str]],
        parse_tsv: TsvParser,
        text_source: str = "manual",
        fetcher: RangeFetcher | None = None,
        revision: str = "main",
        accounting: AccountingOptions | None = None,
        select: SelectSpec = None,
        shard_by_tar: bool = False,
        tsv_hook: Callable[[list[TsvEntry]], list[TsvEntry]] | None = None,
    ) -> None:
        self.name = name
        self.repo_id = repo_id
        self.splits = list(splits)
        self.tsv_path = tsv_path
        self.tar_paths = tar_paths
        self.parse_tsv = parse_tsv
        self.text_source = text_source
        self.revision = revision
        self.fetcher: RangeFetcher = fetcher if fetcher is not None else HttpRangeFetcher()
        self.accounting = AccountingOptions.of(accounting)
        self.select: Select | None = as_select(select)
        self.shard_by_tar = shard_by_tar
        self.tsv_hook = tsv_hook
        self.reports: dict[str, ShardReport] = {}
        self._tsv_cache: dict[str, list[TsvEntry]] = {}

    def list_shards(self) -> list[str]:
        if not self.shard_by_tar:
            return list(self.splits)
        return [
            f"{split}{self.SHARD_SEP}{tar}"
            for split in self.splits
            for tar in self.tar_paths(split)
        ]

    def _url(self, path: str) -> str:
        return hf_resolve_url(self.repo_id, path, revision=self.revision)

    def read_tsv(self, split: str) -> list[TsvEntry]:
        """Parse the split's tsv (fetched once per split, then cached)."""
        cached = self._tsv_cache.get(split)
        if cached is not None:
            return cached
        stream = self.fetcher.open_stream(self._url(self.tsv_path(split)))
        try:
            text = io.TextIOWrapper(stream, encoding="utf-8", newline="")
            entries = self.parse_tsv(text)
        finally:
            stream.close()
        if self.tsv_hook is not None:
            entries = self.tsv_hook(entries)
        self._tsv_cache[split] = entries
        return entries

    def _selected(self, entry: TsvEntry) -> bool:
        if self.select is None:
            return True
        return bool(self.select({**entry.meta, "text": entry.text, "seconds": entry.seconds}))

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
        if self.SHARD_SEP in shard:
            split, tar_path = shard.split(self.SHARD_SEP, 1)
            return self._iter_split(split, limit, start, tars=[tar_path], shard=shard)
        return self._iter_split(shard, limit, start)

    def _iter_split(
        self,
        split: str,
        limit: int | None,
        start: int,
        *,
        tars: Sequence[str] | None = None,
        shard: str | None = None,
    ) -> Iterator[RawUtterance]:
        if limit is not None and limit <= 0:
            return
        shard_name = shard or split
        acc = ShardAccounting(self.name, shard_name)
        entries = self.read_tsv(split)
        by_file: dict[str, TsvEntry] = {}
        unselected: set[str] = set()
        for row in entries:
            if row.file_name in by_file or row.file_name in unselected:
                acc.note(f"duplicate tsv row for {row.file_name}")
                continue
            if not self._selected(row):
                unselected.add(row.file_name)
                continue
            by_file[row.file_name] = row
        seen: set[str] = set()
        position = 0
        produced = 0
        stopped = False
        tar_list = list(tars) if tars is not None else self.tar_paths(split)
        for tar_path in tar_list:
            stream = self.fetcher.open_stream(self._url(tar_path))
            try:
                for member, payload in iter_tar_members(stream):
                    base = posixpath.basename(member)
                    if base.rsplit(".", 1)[-1].lower() not in AUDIO_EXTS:
                        continue
                    if base in unselected:
                        continue
                    entry = by_file.get(base)
                    if entry is None:
                        if start == 0:
                            acc.expect(0.0)
                            acc.miss("not_in_tsv", 0.0, detail=base)
                        continue
                    if base in seen:
                        acc.note(f"duplicate tar member {base}")
                        continue
                    seen.add(base)
                    index = position
                    position += 1
                    if index < start:
                        continue
                    acc.expect(entry.seconds)
                    try:
                        audio, rate = decode_audio(payload)
                    except SourceError:
                        acc.miss("decode_error", entry.seconds, detail=base)
                        continue
                    utt = RawUtterance(
                        source=self.name,
                        utt_id=entry.utt_id,
                        speaker_key=entry.speaker_key,
                        audio=audio,
                        sample_rate=rate,
                        text=entry.text,
                        text_source=self.text_source,
                        meta={
                            **entry.meta,
                            "split": split,
                            "tar": tar_path,
                            SHARD_POSITION_KEY: index,
                        },
                    )
                    acc.extracted(utt.duration)
                    yield utt
                    produced += 1
                    if limit is not None and produced >= limit:
                        stopped = True
                        break
            finally:
                stream.close()
            if stopped:
                break
        partial = stopped or start > 0
        if not partial and tars is None:
            for base, entry in by_file.items():
                if base not in seen:
                    acc.expect(entry.seconds)
                    acc.miss("not_in_tar", entry.seconds, detail=base)
        self.reports[shard_name] = self.accounting.finalize(acc, partial=partial)


# --------------------------------------------------------------------- presets


def _parse_common_voice(handle: IO[str]) -> list[TsvEntry]:
    reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
    out = []
    for row in reader:
        path = (row.get("path") or "").strip()
        if not path:
            continue
        base = posixpath.basename(path)
        meta = {k: v for k, v in row.items() if k is not None and k not in ("sentence",)}
        out.append(
            TsvEntry(
                file_name=base,
                utt_id=base.rsplit(".", 1)[0],
                speaker_key=f"cv_ja/{row.get('client_id') or base}",
                text=row.get("sentence") or "",
                meta=meta,
            )
        )
    return out


CV_DURATIONS_PATH = "transcript/ja/clip_durations.tsv"


def parse_clip_durations(handle: IO[str]) -> dict[str, float]:
    """Common Voice ``clip_durations.tsv`` (``clip\tduration[ms]``) -> ``{clip: seconds}``."""
    out: dict[str, float] = {}
    for i, line in enumerate(handle):
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < 2 or (i == 0 and not parts[1].strip().isdigit()):
            continue
        try:
            out[posixpath.basename(parts[0].strip())] = int(parts[1]) / 1000.0
        except ValueError:
            continue
    return out


def common_voice_ja(
    *,
    splits: Sequence[str] = ("train", "dev", "test"),
    repo_id: str = "fsicoli/common_voice_17_0",
    revision: str = "main",
    fetcher: RangeFetcher | None = None,
    tar_lister: Callable[[str], list[str]] | None = None,
    accounting: AccountingOptions | None = None,
    select: SelectSpec = None,
    shard_by_tar: bool = False,
    durations: bool = False,
) -> TarTsvSource:
    """Common Voice ja (v17 mirror): ``audio/ja/<split>/ja_<split>_N.tar`` +
    ``transcript/ja/<split>.tsv``. Speakers are ``client_id`` hashes (do not try to
    re-identify them).

    The fsicoli/common_voice_17_0 ja mirror has audio only for train/dev/test/other/
    invalidated: of validated (124.3 h) only train+dev+test (30.7 h) has audio.

    ``durations=True`` reads ``transcript/ja/clip_durations.tsv`` once and fills each
    row's ``seconds`` (expected seconds for the accounting; also visible to ``select``).
    """

    def tars(split: str) -> list[str]:
        if tar_lister is not None:
            return tar_lister(split)
        return _hf_tars(repo_id, f"audio/ja/{split}", revision)

    source = TarTsvSource(
        name="cv_ja",
        repo_id=repo_id,
        splits=splits,
        tsv_path=lambda split: f"transcript/ja/{split}.tsv",
        tar_paths=tars,
        parse_tsv=_parse_common_voice,
        text_source="manual",
        fetcher=fetcher,
        revision=revision,
        accounting=accounting,
        select=select,
        shard_by_tar=shard_by_tar,
    )
    if durations:
        cache: dict[str, float] = {}

        def fill(entries: list[TsvEntry]) -> list[TsvEntry]:
            if not cache:
                # A few MB: read it whole. Wrapping the urllib3 raw stream in TextIOWrapper
                # failed on Vast with "I/O operation on closed file" (2026-12-16).
                stream = source.fetcher.open_stream(source._url(CV_DURATIONS_PATH))
                try:
                    data = stream.read()
                finally:
                    stream.close()
                cache.update(parse_clip_durations(io.StringIO(data.decode("utf-8"))))
            for entry in entries:
                entry.seconds = cache.get(entry.file_name, entry.seconds)
            return entries

        source.tsv_hook = fill
    return source


FLEURS_COLUMNS = (
    "id",
    "file_name",
    "raw_transcription",
    "transcription",
    "phonemes",
    "num_samples",
    "gender",
)
FLEURS_RATE = 16000


def _parse_fleurs(handle: IO[str]) -> list[TsvEntry]:
    out = []
    for row in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
        if len(row) < len(FLEURS_COLUMNS):
            continue
        rec = dict(zip(FLEURS_COLUMNS, row, strict=False))
        try:
            seconds = int(rec["num_samples"]) / FLEURS_RATE
        except ValueError:
            seconds = 0.0
        base = posixpath.basename(rec["file_name"])
        out.append(
            TsvEntry(
                file_name=base,
                utt_id=base.rsplit(".", 1)[0],
                speaker_key=f"fleurs_ja/{rec['id']}",
                text=rec["raw_transcription"],
                meta={
                    "sentence_id": rec["id"],
                    "transcription": rec["transcription"],
                    "gender": rec["gender"],
                    "num_samples": rec["num_samples"],
                },
                seconds=seconds,
            )
        )
    return out


def fleurs_ja(
    *,
    splits: Sequence[str] = ("train", "dev", "test"),
    repo_id: str = "google/fleurs",
    revision: str = "main",
    fetcher: RangeFetcher | None = None,
    accounting: AccountingOptions | None = None,
    select: SelectSpec = None,
    shard_by_tar: bool = False,
) -> TarTsvSource:
    """FLEURS ja_jp: ``data/ja_jp/audio/<split>.tar.gz`` + headerless
    ``data/ja_jp/<split>.tsv``. No speaker IDs: ``speaker_key`` is per sentence ID."""
    return TarTsvSource(
        name="fleurs_ja",
        repo_id=repo_id,
        splits=splits,
        tsv_path=lambda split: f"data/ja_jp/{split}.tsv",
        tar_paths=lambda split: [f"data/ja_jp/audio/{split}.tar.gz"],
        parse_tsv=_parse_fleurs,
        text_source="manual",
        fetcher=fetcher,
        revision=revision,
        accounting=accounting,
        select=select,
        shard_by_tar=shard_by_tar,
    )
