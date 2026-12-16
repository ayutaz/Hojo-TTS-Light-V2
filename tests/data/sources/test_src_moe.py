"""moe-speech adapters. No network: in-memory zips / files behind BytesFetcher."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.sources.accounting import AccountingOptions, IncompleteShardError
from hojo_jp.data.sources.base import SHARD_POSITION_KEY, Source
from hojo_jp.data.sources.cursor import CursorStore, iter_resumable
from hojo_jp.data.sources.http import BytesFetcher
from hojo_jp.data.sources.moe import (
    MoeSpeechPlusZipSource,
    MoeSpeechSource,
    is_backup_json,
    parse_moe_transcript,
)

RATE = 44_100
UUID = "0a1b2c3d"


def wav_bytes(seconds: float, value: float = 0.1) -> bytes:
    # Noise, so that deflate cannot shrink the fixture to nothing.
    rng = np.random.default_rng(int(value * 1000))
    wave = rng.uniform(-value, value, int(RATE * seconds)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, RATE, subtype="PCM_16", format="WAV")
    return buf.getvalue()


# ----------------------------------------------------------------- litagin/moe-speech


def make_moe(
    n_wavs: int, transcript_ids: Iterable[int], seconds: float = 0.5
) -> tuple[MoeSpeechSource, BytesFetcher]:
    src = MoeSpeechSource(fetcher=BytesFetcher({}), shards=[UUID])
    blobs: dict[str, bytes] = {}
    files = []
    for i in range(n_wavs):
        name = f"{UUID}_{i:03d}.wav"
        data = wav_bytes(seconds, value=0.01 * (i + 1))
        blobs[src.wav_url(UUID, name)] = data
        files.append((name, len(data)))
    lines = "".join(f"{UUID}_{i:03d}.wav|せりふ{i}\n" for i in transcript_ids)
    blobs[src.transcript_url(UUID)] = lines.encode("utf-8")
    fetcher = BytesFetcher(blobs)
    src.fetcher = fetcher
    src._list_files_fn = lambda uuid: files
    return src, fetcher


def test_parse_transcript() -> None:
    text = "﻿a_000.wav|こんにちは\na_001.wav|そう|です\n\n"
    assert parse_moe_transcript(text) == {"a_000.wav": "こんにちは", "a_001.wav": "そう|です"}


def test_moe_yields_all_with_text() -> None:
    src, _ = make_moe(4, range(4))
    assert isinstance(src, Source)
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == [f"moe:{UUID}:{i:03d}" for i in range(4)]
    assert utts[2].text == "せりふ2"
    assert utts[0].speaker_key == f"moe/{UUID}" and utts[0].text_source == "asr"
    assert utts[0].sample_rate == RATE and utts[0].audio.dtype == np.float32
    assert abs(utts[0].duration - 0.5) < 1e-3
    report = src.reports[UUID]
    assert report.ok and report.expected_count == 4 and report.extracted_count == 4


def test_moe_cap_stops_before_fetching() -> None:
    src, fetcher = make_moe(10, range(10), seconds=1.0)
    src.max_seconds_per_speaker = 2.5
    utts = list(src.iter_utterances())
    assert len(utts) == 3
    # transcript + 3 wavs only
    assert fetcher.stats.requests == 4
    assert src.reports[UUID].ok


def test_moe_missing_wavs_fail_over_threshold() -> None:
    # transcript has 10 lines but only 3 wavs exist.
    src, _ = make_moe(3, range(10))
    with pytest.raises(IncompleteShardError) as info:
        list(src.iter_utterances())
    assert "wav_missing" in str(info.value)


def test_moe_small_gap_only_warns() -> None:
    src, _ = make_moe(40, range(39))  # one wav without transcript
    src.accounting = AccountingOptions(max_missing_ratio=0.05)
    utts = list(src.iter_utterances())
    assert len(utts) == 39
    report = src.reports[UUID]
    assert report.ok and report.missing == {"no_transcript": 1}
    assert report.warnings


def test_moe_start_skips_without_fetch() -> None:
    src, fetcher = make_moe(5, range(5))
    utts = list(src.iter_utterances(start=3))
    assert [u.utt_id[-3:] for u in utts] == ["003", "004"]
    assert fetcher.stats.requests == 1 + 2
    assert src.reports[UUID].partial


def test_moe_limit_is_partial() -> None:
    src, _ = make_moe(5, range(5))
    utts = list(src.iter_utterances(limit=2))
    assert len(utts) == 2
    assert src.reports[UUID].partial and src.reports[UUID].ok


# ------------------------------------------------------------ ayousanz/moe-speech-plus


def plus_zip(
    uuid: str,
    n: int,
    *,
    with_json: Iterable[int] | None = None,
    seconds: float = 0.5,
    rows: dict[int, dict[str, object]] | None = None,
) -> bytes:
    with_json = set(range(n) if with_json is None else with_json)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(n):
            stem = f"data/{uuid}/wav/{uuid}_{i:03d}"
            zf.writestr(f"{stem}.wav", wav_bytes(seconds, 0.01 * (i + 1)))
            if i in with_json:
                row: dict[str, object] = {
                    "anime_whisper_transcription": f"こえ{i}。",
                    "parakeet_jp_transcription": f"こえ{i}",
                    "duration": seconds,
                    "speechMOS": 2.5 + i / 10,
                }
                row.update((rows or {}).get(i, {}))
                zf.writestr(f"{stem}.json", json.dumps(row, ensure_ascii=False))
                zf.writestr(f"{stem}.bak.json", json.dumps({"old": True}))
                zf.writestr(f"{stem}.20240101123456.bak.json", "{}")
                zf.writestr(f"{stem}.json.20240101.bak", "{}")
    return buf.getvalue()


def make_plus(
    blob: bytes, shard: str = "zz000001", **kwargs: object
) -> tuple[MoeSpeechPlusZipSource, BytesFetcher]:
    fetcher = BytesFetcher({f"mem://{shard}.zip": blob})
    src = MoeSpeechPlusZipSource(
        fetcher=fetcher,
        shards=[shard],
        url_fn=lambda s: f"mem://{s}.zip",
        block_size=4096,
        **kwargs,  # type: ignore[arg-type]
    )
    return src, fetcher


@pytest.mark.parametrize(
    ("name", "bak"),
    [
        ("data/a/wav/a_000.json", False),
        ("data/a/wav/a_000.bak.json", True),
        ("data/a/wav/a_000.20240101.bak.json", True),
        ("data/a/wav/a_000.json.20240101.bak", True),
    ],
)
def test_is_backup_json(name: str, bak: bool) -> None:
    assert is_backup_json(name) is bak


def test_plus_pairs_wav_and_json_and_ignores_bak() -> None:
    src, _ = make_plus(plus_zip("u1", 3))
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == ["moe:u1:000", "moe:u1:001", "moe:u1:002"]
    assert utts[1].text == "こえ1。"
    assert utts[1].meta["parakeet_jp_transcription"] == "こえ1"
    assert utts[1].speaker_key == "moe/u1"
    listing = src.listings["zz000001"]
    assert len(listing.wavs) == 3 and len(listing.jsons) == 3 and listing.backups == 9
    assert src.reports["zz000001"].ok and src.reports["zz000001"].expected_count == 3


def test_plus_listing_reads_only_the_tail() -> None:
    blob = plus_zip("u1", 30, seconds=1.0)
    src, fetcher = make_plus(blob)
    _, listing = src.open_listing("zz000001")
    assert len(listing.wavs) == 30
    assert fetcher.stats.bytes < len(blob) // 5


def test_plus_select_and_cap() -> None:
    src, fetcher = make_plus(
        plus_zip("u1", 6, seconds=1.0),
        select=lambda row: row["speechMOS"] >= 2.6,
        max_seconds_per_speaker=2.0,
    )
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == ["moe:u1:001", "moe:u1:002"]
    assert src.reports["zz000001"].ok


def test_plus_missing_json_fails_over_threshold() -> None:
    src, _ = make_plus(plus_zip("u1", 10, with_json=range(3)))
    with pytest.raises(IncompleteShardError) as info:
        list(src.iter_utterances())
    assert "no_json" in str(info.value)


def test_plus_one_missing_json_warns() -> None:
    src, _ = make_plus(
        plus_zip("u1", 30, with_json=range(29)),
        accounting=AccountingOptions(max_missing_ratio=0.05),
    )
    assert len(list(src.iter_utterances())) == 29
    assert src.reports["zz000001"].missing == {"no_json": 1}


def test_plus_resume_with_cursor(tmp_path: Path) -> None:
    blob = plus_zip("u1", 4)
    store = CursorStore(tmp_path / "c.json")
    src, _ = make_plus(blob)
    for _shard, _pos, utt in iter_resumable(src, store, source_name="moe"):
        if utt.utt_id.endswith("001"):
            break
    src2, _ = make_plus(blob)
    rest = [
        u.utt_id
        for _, _, u in iter_resumable(src2, CursorStore(tmp_path / "c.json"), source_name="moe")
    ]
    assert rest == ["moe:u1:001", "moe:u1:002", "moe:u1:003"]


def test_plus_positions_count_missing_entries(tmp_path: Path) -> None:
    # Entry 1 has no json: positions follow the selection order, gaps included.
    blob = plus_zip("u1", 4, with_json=[0, 2, 3])
    lenient = AccountingOptions(max_missing_ratio=0.5)
    src, _ = make_plus(blob, accounting=lenient)
    assert [u.meta[SHARD_POSITION_KEY] for u in src.iter_utterances()] == [0, 2, 3]
    src, _ = make_plus(blob, accounting=lenient)
    resumed = list(src.iter_utterances(start=2))
    assert [(u.utt_id, u.meta[SHARD_POSITION_KEY]) for u in resumed] == [
        ("moe:u1:002", 2),
        ("moe:u1:003", 3),
    ]
    # Cursor round trip across the gap.
    store_path = tmp_path / "c.json"
    src, _ = make_plus(blob, accounting=lenient)
    for _shard, pos, utt in iter_resumable(src, CursorStore(store_path), source_name="moe"):
        if utt.utt_id.endswith("002"):
            assert pos == 2
            break
    src, _ = make_plus(blob, accounting=lenient)
    rest = [u.utt_id for _, _, u in iter_resumable(src, CursorStore(store_path), source_name="moe")]
    assert rest == ["moe:u1:002", "moe:u1:003"]
