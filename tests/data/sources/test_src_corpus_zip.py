"""JVS / JSUT adapters on small zips built in the test (no download)."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.sources.accounting import AccountingOptions, IncompleteShardError
from hojo_jp.data.sources.corpus_zip import (
    JsutSource,
    JvsSource,
    parse_colon_transcript,
    parse_jvs_gender,
)


def wav_bytes(rate: int, seconds: float = 0.2) -> bytes:
    buf = io.BytesIO()
    sf.write(
        buf,
        np.full(int(rate * seconds), 0.05, dtype=np.float32),
        rate,
        subtype="PCM_16",
        format="WAV",
    )
    return buf.getvalue()


def make_jvs(
    path: Path,
    speakers: dict[str, str],
    *,
    n: int = 4,
    wav_ids: Iterable[int] | None = None,
    subsets: Iterable[str] = ("parallel100", "nonpara30", "whisper10"),
) -> Path:
    ids = set(range(n) if wav_ids is None else wav_ids)
    with zipfile.ZipFile(path, "w") as zf:
        lines = ["speaker Male_or_Female minf0 maxf0"]
        for spk, gender in speakers.items():
            lines.append(f"{spk} {gender} 70 300")
            for subset in subsets:
                base = f"jvs_ver1/{spk}/{subset}"
                tx = "".join(
                    f"UTT{subset[:3].upper()}_{i:03d}:{subset}の文{i}。\n" for i in range(n)
                )
                zf.writestr(f"{base}/transcripts_utf8.txt", tx)
                for i in sorted(ids):
                    zf.writestr(
                        f"{base}/wav24kHz16bit/UTT{subset[:3].upper()}_{i:03d}.wav",
                        wav_bytes(24_000),
                    )
        zf.writestr("jvs_ver1/gender_f0range.txt", "\n".join(lines) + "\n")
        zf.writestr("jvs_ver1/README.txt", "readme")
    return path


def test_parsers() -> None:
    assert parse_colon_transcript("﻿A_1:あ:い\nB_2:う\n") == {"A_1": "あ:い", "B_2": "う"}
    assert parse_jvs_gender(
        "speaker Male_or_Female minf0 maxf0\njvs001 M 70 210\njvs002 F 120 400\n"
    ) == {
        "jvs001": "M",
        "jvs002": "F",
    }


def test_jvs_reads_default_subsets(tmp_path: Path) -> None:
    src = JvsSource(make_jvs(tmp_path / "jvs.zip", {"jvs001": "M", "jvs002": "F"}))
    assert src.list_shards() == ["jvs001", "jvs002"]
    utts = list(src.iter_utterances(shard="jvs002"))
    assert len(utts) == 8  # parallel100 + nonpara30, whisper10 excluded
    first = utts[0]
    assert first.utt_id == "jvs:jvs002:parallel100:UTTPAR_000"
    assert first.speaker_key == "jvs/jvs002" and first.text_source == "manual"
    assert first.text == "parallel100の文0。"
    assert first.meta["gender"] == "F" and first.meta["subset"] == "parallel100"
    assert first.sample_rate == 24_000
    assert src.reports["jvs002"].ok and src.reports["jvs002"].expected_count == 8


def test_jvs_subset_selection_and_limit(tmp_path: Path) -> None:
    src = JvsSource(make_jvs(tmp_path / "jvs.zip", {"jvs001": "M"}), subsets=["whisper10"])
    utts = list(src.iter_utterances(limit=3))
    assert [u.meta["subset"] for u in utts] == ["whisper10"] * 3
    assert src.reports["jvs001"].partial


def test_jvs_unknown_subset() -> None:
    with pytest.raises(ValueError):
        JvsSource("x.zip", subsets=["bogus"])


def test_jvs_many_missing_wavs_fail(tmp_path: Path) -> None:
    # transcript lists 10 utterances, the zip has only 3 wavs.
    zip_path = make_jvs(
        tmp_path / "jvs.zip", {"jvs001": "M"}, n=10, wav_ids=range(3), subsets=["parallel100"]
    )
    src = JvsSource(zip_path, subsets=["parallel100"])
    with pytest.raises(IncompleteShardError) as info:
        list(src.iter_utterances())
    assert "wav_missing" in str(info.value)


def test_jvs_one_missing_wav_warns(tmp_path: Path) -> None:
    zip_path = make_jvs(
        tmp_path / "jvs.zip", {"jvs001": "M"}, n=30, wav_ids=[i for i in range(30) if i != 7]
    )
    src = JvsSource(zip_path)
    assert len(list(src.iter_utterances())) == 58
    report = src.reports["jvs001"]
    assert report.ok and report.missing == {"wav_missing": 2} and report.warnings


def test_jvs_start_and_file_object(tmp_path: Path) -> None:
    data = make_jvs(tmp_path / "jvs.zip", {"jvs001": "M"}).read_bytes()
    src = JvsSource(io.BytesIO(data))
    utts = list(src.iter_utterances(shard="jvs001", start=5))
    assert [u.utt_id for u in utts] == [
        "jvs:jvs001:nonpara30:UTTNON_001",
        "jvs:jvs001:nonpara30:UTTNON_002",
        "jvs:jvs001:nonpara30:UTTNON_003",
    ]


def make_jsut(path: Path, subsets: dict[str, int], drop: Iterable[str] = ()) -> Path:
    dropped = set(drop)
    with zipfile.ZipFile(path, "w") as zf:
        for subset, n in subsets.items():
            prefix = subset.upper()
            zf.writestr(
                f"jsut_ver1.1/{subset}/transcript_utf8.txt",
                "".join(f"{prefix}_{i:04d}:{subset}文{i}\n" for i in range(1, n + 1)),
            )
            for i in range(1, n + 1):
                wav_id = f"{prefix}_{i:04d}"
                if wav_id not in dropped:
                    zf.writestr(f"jsut_ver1.1/{subset}/wav/{wav_id}.wav", wav_bytes(48_000))
        zf.writestr("jsut_ver1.1/README.md", "x")
    return path


def test_jsut_reads_subsets(tmp_path: Path) -> None:
    src = JsutSource(make_jsut(tmp_path / "jsut.zip", {"basic5000": 3, "loanword128": 2}))
    assert src.list_shards() == ["basic5000", "loanword128"]
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == [
        "jsut:basic5000:BASIC5000_0001",
        "jsut:basic5000:BASIC5000_0002",
        "jsut:basic5000:BASIC5000_0003",
        "jsut:loanword128:LOANWORD128_0001",
        "jsut:loanword128:LOANWORD128_0002",
    ]
    assert utts[0].text == "basic5000文1" and utts[0].sample_rate == 48_000
    assert utts[0].speaker_key == "jsut/jsut" and utts[0].meta["gender"] == "F"
    assert all(r.ok for r in src.reports.values())


def test_jsut_missing_wavs(tmp_path: Path) -> None:
    zip_path = make_jsut(
        tmp_path / "jsut.zip", {"basic5000": 10}, drop=[f"BASIC5000_{i:04d}" for i in range(1, 8)]
    )
    with pytest.raises(IncompleteShardError):
        list(JsutSource(zip_path).iter_utterances())
    lenient = JsutSource(zip_path, accounting=AccountingOptions(max_missing_ratio=0.9))
    assert len(list(lenient.iter_utterances())) == 3
