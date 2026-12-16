"""Parquet adapters (row-group reads over HTTP Range). No network; pyarrow is optional."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.sources.accounting import AccountingOptions, IncompleteShardError
from hojo_jp.data.sources.base import SHARD_POSITION_KEY, Source, SourceError
from hojo_jp.data.sources.http import BytesFetcher, hf_resolve_url
from hojo_jp.data.sources.parquet import PRESETS, ParquetSource, ParquetSpec

# pyarrow comes with the ``train`` extra, which CI does not install.
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


_RNG = np.random.default_rng(0)


def _audio(seconds: float, rate: int, fmt: str = "WAV") -> bytes:
    # Noise, so that the audio column does not compress away (byte-count tests).
    wave = _RNG.uniform(-0.5, 0.5, int(rate * seconds)).astype("float32")
    buf = io.BytesIO()
    sf.write(buf, wave, rate, format=fmt)
    return buf.getvalue()


def _parquet(table: Any, row_group_size: int) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=row_group_size)
    return buf.getvalue()


AUDIO_STRUCT = pa.struct([("bytes", pa.binary()), ("path", pa.string())])


def _emilia266_table(n: int, bad: set[int] | None = None, seconds: float = 0.25) -> Any:
    bad = bad or set()
    audio = [
        {"bytes": b"not audio" if i in bad else _audio(seconds, 24000), "path": f"{i}.wav"}
        for i in range(n)
    ]
    return pa.table(
        {
            "file_id": [f"JA_B{i:05d}" for i in range(n)],
            "audio": pa.array(audio, type=AUDIO_STRUCT),
            "text_scribe": ["" if i == 1 else f"スクライブ{i}" for i in range(n)],
            "events_scribe": ["[]"] * n,
            "text_emilia": [f"エミリア{i}" for i in range(n)],
            "duration": [seconds] * n,
            "speaker": [f"S{i % 3}" for i in range(n)],
            "language": ["ja"] * n,
            "dnsmos": [2.0 + 0.1 * i for i in range(n)],
        }
    )


def _source(
    preset: str, table: Any, *, row_group_size: int = 3, **kwargs: Any
) -> tuple[ParquetSource, BytesFetcher, str]:
    spec = PRESETS[preset]
    shard = f"{spec.shard_prefix}/train-00000-of-00001.parquet".lstrip("/")
    url = hf_resolve_url(spec.repo_id, shard)
    fetcher = BytesFetcher({url: _parquet(table, row_group_size)})
    src = ParquetSource(spec, fetcher=fetcher, shard_lister=lambda: [shard], **kwargs)
    return src, fetcher, shard


def test_ja_emilia_yodas_266h_columns() -> None:
    src, _, shard = _source("ja_emilia_yodas_266h", _emilia266_table(7))
    assert isinstance(src, Source)
    utts = list(src.iter_utterances())
    assert len(utts) == 7
    u = utts[0]
    assert u.source == "ja_emilia_yodas_266h"
    assert u.utt_id == "JA_B00000"
    assert u.speaker_key == "ja_emilia_yodas_266h/S0"
    assert u.text == "スクライブ0" and u.text_source == "asr"
    assert u.meta["text_emilia"] == "エミリア0"
    assert "audio" not in u.meta
    assert u.sample_rate == 24000
    # Empty text_scribe falls back to text_emilia.
    assert utts[1].text == "エミリア1"
    rep = src.reports[shard]
    assert rep.ok and rep.expected_count == 7 and rep.extracted_seconds == pytest.approx(1.75)


def test_select_skips_audio_column_of_unselected_row_groups() -> None:
    # 1 s per row (~48 kB) so that the file dwarfs pyarrow's 64 kB speculative footer read.
    table = _emilia266_table(9, seconds=1.0)
    src_all, fetch_all, _ = _source("ja_emilia_yodas_266h", table, block_size=256)
    list(src_all.iter_utterances())
    src, fetcher, shard = _source(
        "ja_emilia_yodas_266h", table, block_size=256, select=lambda row: row["dnsmos"] >= 2.75
    )
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == ["JA_B00008"]
    assert src.reports[shard].expected_count == 1
    # Two of three row groups have no selected row: their audio chunks are not fetched.
    assert fetcher.stats.bytes < fetch_all.stats.bytes * 0.6


def test_start_skips_whole_row_groups_and_limit() -> None:
    src, _, shard = _source("ja_emilia_yodas_266h", _emilia266_table(8))
    ids = [u.utt_id for u in src.iter_utterances(shard=shard, start=4, limit=3)]
    assert ids == ["JA_B00004", "JA_B00005", "JA_B00006"]
    assert src.reports[shard].partial


def test_decode_errors_over_threshold_fail(tmp_path: Path) -> None:
    src, _, shard = _source(
        "ja_emilia_yodas_266h",
        _emilia266_table(10, bad={0, 1, 2, 3}),
        accounting=AccountingOptions(report_path=tmp_path / "r.jsonl"),
    )
    with pytest.raises(IncompleteShardError):
        list(src.iter_utterances())
    row = json.loads((tmp_path / "r.jsonl").read_text().splitlines()[0])
    assert row["missing"] == {"decode_error": 4}


def test_single_decode_error_warns_only() -> None:
    src, _, shard = _source(
        "ja_emilia_yodas_266h",
        _emilia266_table(10, bad={5}),
        accounting=AccountingOptions(max_missing_ratio=0.2),
    )
    assert len(list(src.iter_utterances())) == 9
    rep = src.reports[shard]
    assert rep.ok and rep.missing == {"decode_error": 1} and rep.warnings


def test_reazon_has_no_speaker() -> None:
    n = 4
    table = pa.table(
        {
            "audio": pa.array(
                [{"bytes": _audio(0.2, 16000, "FLAC"), "path": f"{i:03d}.flac"} for i in range(n)],
                type=AUDIO_STRUCT,
            ),
            "transcription": [f"放送{i}" for i in range(n)],
            "transcription/en_gpt3.5": ["en"] * n,
        }
    )
    src, _, shard = _source("reazon_ja_asr", table)
    utts = list(src.iter_utterances())
    assert utts[2].utt_id == f"{shard}:2"
    assert utts[2].speaker_key == f"reazon/{shard}:2"
    assert utts[2].meta["speaker_label"] == "none"
    assert utts[2].meta["audio_path"] == "002.flac"
    assert utts[2].text == "放送2" and utts[2].sample_rate == 16000


def test_yodalingua_binary_audio_column() -> None:
    n = 3
    table = pa.table(
        {
            "__key__": [f"k{i}" for i in range(n)],
            "mp3": pa.array([_audio(0.2, 24000, "MP3") for _ in range(n)], type=pa.binary()),
            "text": [f"文{i}" for i in range(n)],
            "language": ["ja"] * n,
            "speaker_id": ["spkA"] * n,
            "dnsmos": [3.0] * n,
        }
    )
    src, _, _ = _source("yodalingua_ja", table)
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == ["k0", "k1", "k2"]
    assert utts[0].speaker_key == "yodalingua_ja/spkA"
    assert utts[0].meta["dnsmos"] == 3.0


def test_custom_spec_and_missing_text_is_reported() -> None:
    spec = ParquetSpec(
        name="toy",
        repo_id="me/toy",
        shard_prefix="data",
        audio_column="audio",
        text_columns=("text",),
        text_source="manual",
    )
    table = pa.table(
        {
            "audio": pa.array([{"bytes": _audio(0.1, 8000), "path": "a"}] * 3, type=AUDIO_STRUCT),
            "text": ["a", None, "c"],
        }
    )
    url = hf_resolve_url("me/toy", "data/x.parquet")
    src = ParquetSource(
        spec,
        fetcher=BytesFetcher({url: _parquet(table, 2)}),
        shard_lister=lambda: ["data/x.parquet"],
        accounting=AccountingOptions(max_missing_ratio=0.5),
    )
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == ["data/x.parquet:0", "data/x.parquet:2"]
    assert utts[0].speaker_key == "toy/data/x.parquet:0"
    assert src.reports["data/x.parquet"].missing == {"no_text": 1}


def test_positions_count_missing_rows_and_match_start() -> None:
    src, _, shard = _source(
        "ja_emilia_yodas_266h",
        _emilia266_table(8, bad={2, 4}),
        accounting=AccountingOptions(max_missing_ratio=0.5),
    )
    full = list(src.iter_utterances(shard=shard))
    assert [u.meta[SHARD_POSITION_KEY] for u in full] == [0, 1, 3, 5, 6, 7]
    for k in (2, 3, 4, 6):
        resumed = list(src.iter_utterances(shard=shard, start=k))
        assert [u.utt_id for u in resumed] == [
            u.utt_id for u in full if u.meta[SHARD_POSITION_KEY] >= k
        ]


def test_positions_with_select_count_selected_rows_only() -> None:
    src, _, shard = _source(
        "ja_emilia_yodas_266h", _emilia266_table(9), select=lambda row: row["dnsmos"] >= 2.45
    )
    full = list(src.iter_utterances(shard=shard))
    assert [u.utt_id for u in full] == [f"JA_B{i:05d}" for i in range(5, 9)]
    assert [u.meta[SHARD_POSITION_KEY] for u in full] == [0, 1, 2, 3]
    resumed = list(src.iter_utterances(shard=shard, start=2))
    assert [u.utt_id for u in resumed] == ["JA_B00007", "JA_B00008"]


def test_schema_mismatch_is_an_error() -> None:
    table = pa.table({"audio": pa.array([b"x"], type=pa.binary()), "sentence": ["a"]})
    src, _, _ = _source("ja_emilia_yodas_266h", table)
    with pytest.raises(SourceError):
        list(src.iter_utterances())
