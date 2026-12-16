"""Parquet adapters: row-group reads over HTTP Range (the file is never fully downloaded).

``pyarrow.parquet.ParquetFile`` is opened on a :class:`~hojo_jp.data.sources.http.RangeFile`,
so only the footer and the column chunks of the row groups actually read are fetched.
With ``select`` the non-audio columns of a row group are read first and the audio
column only when at least one row is selected.

Positions (``start`` / ``meta[SHARD_POSITION_KEY]``) count selected rows in file
order, including rows that end up missing (no text, decode error). Row groups that
lie entirely before ``start`` are skipped without reading (without ``select``) or
after reading only the small metadata columns (with ``select``).

``pyarrow`` (``train`` extra) is imported lazily.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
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

Select = Callable[[dict[str, Any]], bool]


@dataclass(frozen=True)
class ParquetSpec:
    """Column mapping of one parquet dataset.

    ``audio_column`` holds either ``struct{bytes, path}`` (HF ``Audio``) or raw bytes.
    ``text_columns`` are tried in order; the first non-empty value is the text.
    Without ``speaker_column`` each utterance is its own speaker
    (``"<speaker_prefix>/<utt_id>"``). Without ``id_column`` the ID is
    ``"<shard>:<row>"``.
    """

    name: str
    repo_id: str
    shard_prefix: str
    audio_column: str
    text_columns: tuple[str, ...]
    text_source: str
    speaker_column: str | None = None
    speaker_prefix: str | None = None
    id_column: str | None = None
    duration_column: str | None = None
    extra_meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def key_prefix(self) -> str:
        return self.speaker_prefix or self.name


PRESETS: dict[str, ParquetSpec] = {
    # MrDragonFox/JA_Emilia_Yodas_266h (CC BY 4.0, no gate). Columns checked on the real
    # footer: file_id, audio{bytes,path}, text_scribe, events_scribe, CE, CU, PC, PQ,
    # text_emilia, duration, speaker, language, dnsmos, phone_count.
    "ja_emilia_yodas_266h": ParquetSpec(
        name="ja_emilia_yodas_266h",
        repo_id="MrDragonFox/JA_Emilia_Yodas_266h",
        shard_prefix="data",
        audio_column="audio",
        text_columns=("text_scribe", "text_emilia"),
        text_source="asr",
        speaker_column="speaker",
        id_column="file_id",
        duration_column="duration",
    ),
    # japanese-asr/ja_asr.reazon_speech_all (no gate, 16 kHz, no speaker labels).
    # Columns checked: audio{bytes,path}, transcription, transcription/en_gpt3.5.
    "reazon_ja_asr": ParquetSpec(
        name="reazon",
        repo_id="japanese-asr/ja_asr.reazon_speech_all",
        shard_prefix="subset_0",
        audio_column="audio",
        text_columns=("transcription",),
        text_source="asr",
        extra_meta={"speaker_label": "none"},
    ),
    # mythicinfinity/libritts_r (CC BY 4.0, no gate, 24 kHz): English replay data
    # (docs/datasets/replay-en-zh.md). Files: data/train.clean.100/train.clean.100-000NN-of-
    # 00018.parquet (18 files, 9.24 GB, 53.8 h, 247 speakers; listed 2026-12-17). Columns
    # from the dataset card (audio, text_normalized, text_original, speaker_id, path,
    # chapter_id, id); not read from a footer yet, ParquetSource checks them on open.
    # text_original keeps case and punctuation (what a user types at inference).
    "libritts_r_clean100": ParquetSpec(
        name="libritts_r",
        repo_id="mythicinfinity/libritts_r",
        shard_prefix="data/train.clean.100",
        audio_column="audio",
        text_columns=("text_original", "text_normalized"),
        text_source="script",
        speaker_column="speaker_id",
        id_column="id",
        extra_meta={"language": "en"},
    ),
    # Thomcles/YodaLingua-Japanese (gated, not approved yet: columns from the card).
    "yodalingua_ja": ParquetSpec(
        name="yodalingua_ja",
        repo_id="Thomcles/YodaLingua-Japanese",
        shard_prefix="data",
        audio_column="mp3",
        text_columns=("text",),
        text_source="asr",
        speaker_column="speaker_id",
        id_column="__key__",
    ),
}


def _hf_parquets(repo_id: str, prefixes: Sequence[str], revision: str) -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    out: list[str] = []
    for prefix in prefixes:
        items = api.list_repo_tree(
            repo_id, repo_type="dataset", path_in_repo=prefix, recursive=True, revision=revision
        )
        out += [i.path for i in items if i.path.endswith(".parquet")]
    return sorted(out)


def _audio_bytes(value: Any) -> bytes | None:
    if isinstance(value, Mapping):
        value = value.get("bytes")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return None


class ParquetSource:
    """Generic parquet adapter. Shards are repo paths of ``.parquet`` files."""

    def __init__(
        self,
        spec: ParquetSpec | str,
        *,
        fetcher: RangeFetcher | None = None,
        revision: str = "main",
        shard_prefixes: Sequence[str] | None = None,
        shard_lister: Callable[[], list[str]] | None = None,
        select: SelectSpec = None,
        accounting: AccountingOptions | None = None,
        block_size: int = 1 << 20,
    ) -> None:
        self.spec = PRESETS[spec] if isinstance(spec, str) else spec
        self.name = self.spec.name
        self.revision = revision
        self.fetcher: RangeFetcher = fetcher if fetcher is not None else HttpRangeFetcher()
        self.shard_prefixes = list(shard_prefixes or [self.spec.shard_prefix])
        self._lister = shard_lister
        self.select: Select | None = as_select(select)
        self.accounting = AccountingOptions.of(accounting)
        self.block_size = block_size
        self.reports: dict[str, ShardReport] = {}

    def list_shards(self) -> list[str]:
        if self._lister is not None:
            return sorted(self._lister())
        return _hf_parquets(self.spec.repo_id, self.shard_prefixes, self.revision)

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

    def _check_columns(self, names: list[str]) -> None:
        spec = self.spec
        wanted = [spec.audio_column, *spec.text_columns]
        wanted += [c for c in (spec.speaker_column, spec.id_column, spec.duration_column) if c]
        absent = [c for c in wanted if c not in names]
        if absent:
            raise SourceError(f"{spec.name}: columns {absent} not in parquet schema {names}")

    def _iter_shard(self, shard: str, limit: int | None, start: int) -> Iterator[RawUtterance]:
        if limit is not None and limit <= 0:
            return
        import pyarrow.parquet as pq

        spec = self.spec
        url = hf_resolve_url(spec.repo_id, shard, revision=self.revision)
        handle = RangeFile(self.fetcher, url, block_size=self.block_size)
        pfile = pq.ParquetFile(handle)
        names = list(pfile.schema_arrow.names)
        self._check_columns(names)
        meta_cols = [c for c in names if c != spec.audio_column]
        acc = ShardAccounting(self.name, shard)
        position = 0
        row_base = 0
        produced = 0
        stopped = False
        for group in range(pfile.num_row_groups):
            n_rows = pfile.metadata.row_group(group).num_rows
            if self.select is None:
                if position + n_rows <= start:
                    position += n_rows
                    row_base += n_rows
                    continue
                table = pfile.read_row_group(group)
                rows = table.select(meta_cols).to_pylist()
                selected = list(range(len(rows)))
            else:
                rows = pfile.read_row_group(group, columns=meta_cols).to_pylist()
                selected = [i for i, row in enumerate(rows) if self.select(row)]
                if not selected or position + len(selected) <= start:
                    position += len(selected)
                    row_base += n_rows
                    continue
                table = pfile.read_row_group(group, columns=[spec.audio_column])
            if table.num_rows != n_rows:
                acc.note(f"row group {group}: {table.num_rows} rows read, footer says {n_rows}")
            audio_col = table.column(spec.audio_column)
            for i in selected:
                index = position
                position += 1
                if index < start:
                    continue
                row = rows[i]
                row_id = row_base + i
                utt = self._make(shard, row, audio_col[i].as_py(), row_id, index, acc)
                if utt is None:
                    continue
                yield utt
                produced += 1
                if limit is not None and produced >= limit:
                    stopped = True
                    break
            row_base += n_rows
            if stopped:
                break
        self.reports[shard] = self.accounting.finalize(acc, partial=stopped or start > 0)

    def _make(
        self,
        shard: str,
        row: dict[str, Any],
        audio_value: Any,
        row_id: int,
        index: int,
        acc: ShardAccounting,
    ) -> RawUtterance | None:
        spec = self.spec
        seconds = 0.0
        if spec.duration_column and row.get(spec.duration_column) is not None:
            seconds = float(row[spec.duration_column])
        utt_id = str(row[spec.id_column]) if spec.id_column else f"{shard}:{row_id}"
        acc.expect(seconds)
        text = next(
            (str(row[c]).strip() for c in spec.text_columns if row.get(c) and str(row[c]).strip()),
            "",
        )
        if not text:
            acc.miss("no_text", seconds, detail=utt_id)
            return None
        data = _audio_bytes(audio_value)
        if not data:
            acc.miss("audio_missing", seconds, detail=utt_id)
            return None
        try:
            audio, rate = decode_audio(data)
        except SourceError:
            acc.miss("decode_error", seconds, detail=utt_id)
            return None
        if spec.speaker_column and row.get(spec.speaker_column):
            speaker_key = f"{spec.key_prefix}/{row[spec.speaker_column]}"
        else:
            speaker_key = f"{spec.key_prefix}/{utt_id}"
        meta: dict[str, Any] = {**row, **spec.extra_meta, "shard": shard, "row": row_id}
        if isinstance(audio_value, Mapping) and audio_value.get("path"):
            meta["audio_path"] = audio_value["path"]
        meta[SHARD_POSITION_KEY] = index
        utt = RawUtterance(
            source=self.name,
            utt_id=utt_id,
            speaker_key=speaker_key,
            audio=audio,
            sample_rate=rate,
            text=text,
            text_source=spec.text_source,
            meta=meta,
        )
        acc.extracted(utt.duration)
        return utt
