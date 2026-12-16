"""Phase 2 additions: declarative select, per-character caps, prefetch, scores from the
moe-speech-plus JSON. No network: BytesFetcher only."""

from __future__ import annotations

import threading
import time

import pytest

from hojo_jp.data.sources.accounting import AccountingOptions
from hojo_jp.data.sources.base import as_select, lookup, make_select
from hojo_jp.data.sources.http import BytesFetcher, RangeFile
from hojo_jp.data.sources.moe import (
    MoeSpeechSource,
    iter_plan,
    low_f0_characters,
    map_ordered,
    parse_moe_info,
)
from tests.data.sources.test_src_moe import UUID, make_moe, make_plus, plus_zip, wav_bytes

INFO_CSV = (
    "name,num_files,total_duration_min,f0_mean\n"
    f"{UUID},10,5.0,150.5\n"
    "ffff0000,20,9.0,320.0\n"
    "eeee0000,5,1.0,\n"
)


# ------------------------------------------------------------------ select rules


def test_select_rules_nested_fields_and_missing() -> None:
    keep = make_select(
        [
            {"field": "Audio_Emotion_Scores.Sexual1", "max": 0.5},
            {"field": "dnsmos", "min": 3.0, "missing": "drop"},
            {"field": "gender", "in": ["male", "female"]},
        ]
    )
    assert keep({"Audio_Emotion_Scores": {"Sexual1": 0.2}, "dnsmos": 3.1, "gender": "male"})
    assert not keep({"Audio_Emotion_Scores": {"Sexual1": 0.9}, "dnsmos": 3.1, "gender": "male"})
    assert not keep({"dnsmos": None, "gender": "male"})  # dnsmos missing -> drop
    assert keep({"dnsmos": "3.5", "gender": "female"})  # Sexual1 missing -> keep
    assert not keep({"dnsmos": 3.5, "gender": "other"})


def test_select_any_dotted_literal_and_passthrough() -> None:
    either = make_select({"any": [{"field": "a", "eq": 1}, {"field": "b", "gt": 2}]})
    assert either({"a": 1}) and either({"b": 3}) and not either({"a": 0, "b": 2})
    assert lookup({"x.y": 1, "x": {"y": 2}}, "x.y") == 1
    fn = lambda row: True  # noqa: E731
    assert as_select(fn) is fn and as_select(None) is None
    with pytest.raises(ValueError):
        make_select([{"field": "a", "bogus": 1}])
    with pytest.raises(TypeError):
        as_select(3)


# ------------------------------------------------------------- caps from info.csv


def test_parse_info_and_low_f0() -> None:
    info = parse_moe_info("﻿" + INFO_CSV)
    assert info[UUID]["f0_mean"] == pytest.approx(150.5)
    assert low_f0_characters(info, 180.0) == [UUID]  # NaN F0 is never "low"


def test_moe_low_f0_character_is_not_capped() -> None:
    src, fetcher = make_moe(6, range(6), seconds=1.0)
    src.fetcher.blobs["mem://info.csv"] = INFO_CSV.encode()  # type: ignore[attr-defined]
    capped = MoeSpeechSource(
        fetcher=fetcher,
        shards=[UUID],
        max_seconds_per_speaker=2.5,
        info_csv="mem://info.csv",
        prefetch=0,
    )
    capped._list_files_fn = src._list_files_fn
    assert len(list(capped.iter_utterances())) == 3
    uncapped = MoeSpeechSource(
        fetcher=fetcher,
        shards=[UUID],
        max_seconds_per_speaker=2.5,
        uncap_below_f0_hz=180.0,
        info_csv="mem://info.csv",
        prefetch=4,
    )
    uncapped._list_files_fn = src._list_files_fn
    assert len(list(uncapped.iter_utterances())) == 6
    assert uncapped.caps.uncapped() == {UUID}


# -------------------------------------------------------------------- prefetch


def test_prefetch_keeps_order_and_matches_sequential() -> None:
    seq, _ = make_moe(12, range(12))
    seq.prefetch = 0
    par, fetcher = make_moe(12, range(12))
    par.prefetch = 5
    a = [(u.utt_id, u.meta["shard_position"], u.audio.sum()) for u in seq.iter_utterances()]
    b = [(u.utt_id, u.meta["shard_position"], u.audio.sum()) for u in par.iter_utterances()]
    assert a == b
    assert par.reports[UUID].ok and par.reports[UUID].extracted_count == 12


def test_prefetch_runs_reads_concurrently() -> None:
    from hojo_jp.data.sources.moe import PlanEntry

    active = 0
    peak = 0
    lock = threading.Lock()
    data = wav_bytes(0.1)

    def read() -> bytes:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return data

    plan = [
        PlanEntry(key=str(i), expected_seconds=0.1, utt_id=f"u{i}", speaker_key="s", read=read)
        for i in range(8)
    ]
    reports: dict = {}
    out = list(
        iter_plan(
            source="t",
            shard="s",
            plan=plan,
            start=2,
            limit=None,
            accounting=AccountingOptions(),
            reports=reports,
            prefetch=4,
        )
    )
    assert [u.utt_id for u in out] == [f"u{i}" for i in range(2, 8)]
    assert peak > 1
    assert reports["s"].partial


def test_map_ordered_returns_errors_in_place() -> None:
    def fn(x: int) -> int:
        if x == 2:
            raise ValueError("boom")
        return x * 10

    out = map_ordered(fn, [1, 2, 3], workers=3)
    assert out[0] == 10 and isinstance(out[1], ValueError) and out[2] == 30


def test_range_file_is_thread_safe() -> None:
    blob = bytes(range(256)) * 4096
    rf = RangeFile(BytesFetcher({"m": blob}), "m", block_size=1024, max_blocks=4)
    errors: list[BaseException] = []

    def work(seed: int) -> None:
        try:
            for k in range(200):
                start = (seed * 7919 + k * 104729) % (len(blob) - 3000)
                assert rf.read_range(start, start + 1500) == blob[start : start + 1500]
        except BaseException as error:  # pragma: no cover - reported below
            errors.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(rf._cache) <= 4


# ------------------------------------------- scores from moe-speech-plus (select)


def test_moe_scores_select_drops_adult_rows_and_keeps_audio_repo() -> None:
    src, fetcher = make_moe(5, range(5), seconds=0.5)
    blob = plus_zip(UUID, 5, rows={1: {"Audio_Emotion_Scores": {"Sexual1": 0.9}}})
    fetcher.blobs[f"mem://{UUID}.zip"] = blob
    scored = MoeSpeechSource(
        fetcher=fetcher,
        shards=[UUID],
        scores_url_fn=lambda u: f"mem://{u}.zip",
        select=[{"field": "Audio_Emotion_Scores.Sexual1", "max": 0.5}],
        text_field="anime_whisper_transcription",
        prefetch=3,
    )
    scored._list_files_fn = src._list_files_fn
    utts = list(scored.iter_utterances())
    assert [u.utt_id[-3:] for u in utts] == ["000", "002", "003", "004"]
    assert utts[0].text == "こえ0。"  # text from the scores row
    assert utts[0].meta["scores"]["speechMOS"] == pytest.approx(2.5)
    assert utts[0].meta["repo"] == "litagin/moe-speech"
    assert scored.reports[UUID].ok


def test_moe_select_without_scores_repo_is_an_error() -> None:
    with pytest.raises(ValueError):
        MoeSpeechSource(fetcher=BytesFetcher({}), select=[{"field": "a", "max": 1}])


def test_plus_rules_select_and_uncapped(tmp_path) -> None:  # type: ignore[no-untyped-def]
    info = tmp_path / "info.csv"
    info.write_text("name,num_files,total_duration_min,f0_mean\nzz000001,6,0.1,120\n")
    blob = plus_zip("u1", 6, seconds=1.0, rows={2: {"Audio_Emotion_Scores": {"Sexual2": 0.8}}})
    src, _ = make_plus(
        blob,
        select=[{"field": "Audio_Emotion_Scores.Sexual2", "max": 0.5}],
        max_seconds_per_speaker=2.0,
        uncap_below_f0_hz=180.0,
        info_csv=str(info),
        prefetch=2,
    )
    utts = list(src.iter_utterances())
    assert [u.utt_id[-3:] for u in utts] == ["000", "001", "003", "004", "005"]


def test_accounting_options_from_yaml_mapping(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from hojo_jp.data.sources.accounting import AccountingOptions as Opts
    from hojo_jp.data.sources.corpus_zip import JvsSource

    opts = Opts.of({"max_missing_ratio": 0.2, "report_path": str(tmp_path / "r.jsonl")})
    assert opts.max_missing_ratio == 0.2 and opts.report_path == tmp_path / "r.jsonl"
    assert Opts.of(None, max_missing_ratio=0.05).max_missing_ratio == 0.05
    assert Opts.of(opts) is opts
    with pytest.raises(ValueError):
        Opts.of({"bogus": 1})
    jvs = JvsSource(tmp_path / "none.zip", accounting={"duration_tolerance": 0.5})
    assert jvs.accounting.max_missing_ratio == 0.05 and jvs.accounting.duration_tolerance == 0.5
