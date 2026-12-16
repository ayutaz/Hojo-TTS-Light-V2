"""Dataset adapters (streaming / partial download) for Japanese speech corpora.

See ``docs/datasets/sources.md``. Heavy optional imports (pyarrow, huggingface_hub
listings) happen inside the adapters, so importing this package is cheap.
"""

from hojo_jp.data.sources.accounting import (
    AccountingOptions,
    IncompleteShardError,
    ShardAccounting,
    ShardReport,
)
from hojo_jp.data.sources.aishell3 import Aishell3Source
from hojo_jp.data.sources.base import SHARD_POSITION_KEY, RawUtterance, Source, SourceError
from hojo_jp.data.sources.corpus_zip import JsutSource, JvsSource
from hojo_jp.data.sources.cursor import CursorStore, iter_resumable
from hojo_jp.data.sources.gol import GolSource, SpeakerSelection, speakers_in_many_games
from hojo_jp.data.sources.http import BytesFetcher, HttpRangeFetcher, LocalFetcher, RangeFile
from hojo_jp.data.sources.moe import MoeSpeechPlusZipSource, MoeSpeechSource
from hojo_jp.data.sources.parquet import PRESETS as PARQUET_PRESETS
from hojo_jp.data.sources.parquet import ParquetSource, ParquetSpec
from hojo_jp.data.sources.stream import EmiliaSource, TarTsvSource, common_voice_ja, fleurs_ja

__all__ = [
    "PARQUET_PRESETS",
    "SHARD_POSITION_KEY",
    "AccountingOptions",
    "Aishell3Source",
    "BytesFetcher",
    "CursorStore",
    "EmiliaSource",
    "GolSource",
    "HttpRangeFetcher",
    "IncompleteShardError",
    "JsutSource",
    "JvsSource",
    "LocalFetcher",
    "MoeSpeechPlusZipSource",
    "MoeSpeechSource",
    "ParquetSource",
    "ParquetSpec",
    "RangeFile",
    "RawUtterance",
    "ShardAccounting",
    "ShardReport",
    "Source",
    "SourceError",
    "SpeakerSelection",
    "TarTsvSource",
    "common_voice_ja",
    "fleurs_ja",
    "iter_resumable",
    "speakers_in_many_games",
]
