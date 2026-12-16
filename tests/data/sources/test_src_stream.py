"""WebDataset (Emilia) and tar+tsv (Common Voice / FLEURS) adapters. No network."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.sources.accounting import AccountingOptions, IncompleteShardError
from hojo_jp.data.sources.base import SHARD_POSITION_KEY, Source
from hojo_jp.data.sources.http import BytesFetcher, hf_resolve_url
from hojo_jp.data.sources.stream import (
    EmiliaSource,
    TarTsvSource,
    common_voice_ja,
    fleurs_ja,
    iter_webdataset,
)


def _audio(seconds: float, rate: int, fmt: str = "WAV", value: float = 0.1) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.full(int(rate * seconds), value, dtype="float32"), rate, format=fmt)
    return buf.getvalue()


def _tar(members: list[tuple[str, bytes]], mode: str = "w") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode=mode) as tf:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


# ----------------------------------------------------------------- WebDataset grouping


def test_iter_webdataset_groups_by_key_regardless_of_order() -> None:
    blob = _tar(
        [
            ("JA/a.json", b"{}"),
            ("JA/a.mp3", b"A"),
            ("JA/b.mp3", b"B"),
            ("JA/b.json", b"{}"),
            ("JA/c.tar.json", b"{}"),
        ]
    )
    samples = list(iter_webdataset(io.BytesIO(blob)))
    assert [s.key for s in samples] == ["JA/a", "JA/b", "JA/c"]
    assert samples[1].files == {"mp3": b"B", "json": b"{}"}
    assert set(samples[2].files) == {"tar.json"}


# ----------------------------------------------------------------- Emilia


def _emilia_sample(
    i: int, speaker: str, dnsmos: float, seconds: float = 0.5
) -> list[tuple[str, bytes]]:
    key = f"JA_B00000_S0000{speaker}_W{i:06d}"
    meta = {
        "id": key,
        "wav": f"JA_B00000/{key}.mp3",
        "text": f"こんにちは{i}",
        "duration": seconds,
        "speaker": f"JA_B00000_S0000{speaker}",
        "language": "ja",
        "dnsmos": dnsmos,
    }
    mp3 = _audio(seconds, 24000, "MP3")
    pair = [(f"{key}.json", json.dumps(meta).encode()), (f"{key}.mp3", mp3)]
    return pair if i % 2 else pair[::-1]


def _emilia_fixture(
    n: int = 6, drop_mp3: set[int] | None = None
) -> tuple[EmiliaSource, BytesFetcher]:
    shard = "Emilia/JA/JA-B000000.tar"
    members: list[tuple[str, bytes]] = []
    for i in range(n):
        pair = _emilia_sample(i, str(i % 2), dnsmos=2.0 + i * 0.2)
        if drop_mp3 and i in drop_mp3:
            pair = [m for m in pair if not m[0].endswith(".mp3")]
        members += pair
    url = hf_resolve_url("amphion/Emilia-Dataset", shard)
    fetcher = BytesFetcher({url: _tar(members)})
    src = EmiliaSource("Emilia/JA", fetcher=fetcher, shard_lister=lambda: [shard])
    return src, fetcher


def test_emilia_yields_utterances() -> None:
    src, _ = _emilia_fixture()
    assert isinstance(src, Source)
    assert src.list_shards() == ["Emilia/JA/JA-B000000.tar"]
    utts = list(src.iter_utterances())
    assert len(utts) == 6
    u = utts[0]
    assert u.source == "emilia_ja"
    assert u.utt_id == "JA_B00000_S00000_W000000"
    assert u.speaker_key == "emilia_ja/JA_B00000_S00000"
    assert u.text == "こんにちは0" and u.text_source == "asr"
    assert u.sample_rate == 24000 and u.audio.dtype == np.float32
    assert u.meta["dnsmos"] == pytest.approx(2.0)
    rep = src.reports["Emilia/JA/JA-B000000.tar"]
    assert rep.ok and rep.expected_count == 6 and rep.extracted_count == 6


def test_emilia_yodas_name_and_select_skips_decoding() -> None:
    shard = "Emilia-YODAS/JA/JA-B000000.tar"
    members: list[tuple[str, bytes]] = []
    for i in range(4):
        members += _emilia_sample(i, "1", dnsmos=2.0 + i)
    url = hf_resolve_url("amphion/Emilia-Dataset", shard)
    src = EmiliaSource(
        "Emilia-YODAS/JA",
        fetcher=BytesFetcher({url: _tar(members)}),
        shard_lister=lambda: [shard],
        select=lambda meta: meta["dnsmos"] >= 3.5,
    )
    utts = list(src.iter_utterances())
    assert [u.meta["dnsmos"] for u in utts] == [4.0, 5.0]
    assert utts[0].source == "emilia_yodas_ja"
    assert utts[0].speaker_key.startswith("emilia_yodas_ja/")
    assert src.reports[shard].expected_count == 2


def test_emilia_start_and_limit() -> None:
    src, _ = _emilia_fixture()
    shard = "Emilia/JA/JA-B000000.tar"
    ids = [u.utt_id for u in src.iter_utterances(shard=shard, start=2, limit=3)]
    assert ids == [f"JA_B00000_S0000{i % 2}_W{i:06d}" for i in (2, 3, 4)]
    assert src.reports[shard].partial
    with pytest.raises(ValueError):
        list(src.iter_utterances(start=1))


def test_emilia_missing_audio_over_threshold_fails(tmp_path: Path) -> None:
    src, _ = _emilia_fixture(n=10, drop_mp3={1, 2, 3, 4, 5})
    src.accounting = AccountingOptions(report_path=tmp_path / "r.jsonl")
    with pytest.raises(IncompleteShardError):
        list(src.iter_utterances())
    row = json.loads((tmp_path / "r.jsonl").read_text().splitlines()[0])
    assert row["missing"] == {"audio_missing": 5}


def test_emilia_single_missing_audio_warns_only() -> None:
    src, _ = _emilia_fixture(n=10, drop_mp3={3})
    src.accounting = AccountingOptions(max_missing_ratio=0.2)
    assert len(list(src.iter_utterances())) == 9
    rep = src.reports["Emilia/JA/JA-B000000.tar"]
    assert rep.ok and rep.missing == {"audio_missing": 1} and rep.warnings


# ----------------------------------------------------------------- Common Voice


CV_HEADER = (
    "client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes\tage\tgender\taccents\tlocale"
)


def _cv_fixture(
    n_tsv: int, n_tar: int, extra_tar: int = 0
) -> tuple[TarTsvSource, dict[str, bytes]]:
    rows = [CV_HEADER]
    members = []
    for i in range(n_tsv):
        name = f"common_voice_ja_{1000 + i}.mp3"
        rows.append(f'spk{i % 3}\t{name}\ts{i}\t"文{i}"です\t2\t0\ttwenties\tfemale\t\tja')
        if i < n_tar:
            members.append((f"ja_train_0/{name}", _audio(0.3, 48000, "MP3")))
    for j in range(extra_tar):
        members.append((f"ja_train_0/common_voice_ja_9{j}.mp3", _audio(0.3, 48000, "MP3")))
    repo = "fsicoli/common_voice_17_0"
    blobs = {
        hf_resolve_url(repo, "transcript/ja/train.tsv"): ("\n".join(rows) + "\n").encode(),
        hf_resolve_url(repo, "audio/ja/train/ja_train_0.tar"): _tar(members),
    }
    src = common_voice_ja(
        splits=("train",),
        fetcher=BytesFetcher(blobs),
        tar_lister=lambda split: [f"audio/ja/{split}/ja_{split}_0.tar"],
    )
    return src, blobs


def test_common_voice_matches_tsv_and_tar() -> None:
    src, _ = _cv_fixture(4, 4)
    assert src.list_shards() == ["train"]
    utts = list(src.iter_utterances(shard="train"))
    assert len(utts) == 4
    u = utts[1]
    assert u.source == "cv_ja"
    assert u.utt_id == "common_voice_ja_1001"
    assert u.speaker_key == "cv_ja/spk1"
    assert u.text == '"文1"です'  # quotes kept verbatim (QUOTE_NONE)
    assert u.text_source == "manual"
    assert u.meta["gender"] == "female"
    assert src.reports["train"].ok


def test_common_voice_tsv_rows_missing_from_tar_fail() -> None:
    src, _ = _cv_fixture(10, 3)
    with pytest.raises(IncompleteShardError) as info:
        list(src.iter_utterances())
    assert "not_in_tar" in str(info.value)


def test_common_voice_tar_member_not_in_tsv_is_recorded() -> None:
    src, _ = _cv_fixture(50, 50, extra_tar=1)
    src.accounting = AccountingOptions(max_missing_ratio=0.05)
    assert len(list(src.iter_utterances())) == 50
    rep = src.reports["train"]
    assert rep.ok and rep.missing == {"not_in_tsv": 1}


def test_common_voice_resume_start() -> None:
    src, _ = _cv_fixture(5, 5)
    ids = [u.utt_id for u in src.iter_utterances(shard="train", start=3)]
    assert ids == ["common_voice_ja_1003", "common_voice_ja_1004"]


# ----------------------------------------------------------------- FLEURS


def test_fleurs_reads_headerless_tsv_and_targz() -> None:
    repo = "google/fleurs"
    rows = []
    members = []
    for i in range(3):
        fname = f"{100 + i}.wav"
        rows.append(f"{7 + i // 2}\t{fname}\t生テキスト{i}\t正規化{i}\tp h\t{16000 // 2}\tFEMALE")
        members.append((f"train/{fname}", _audio(0.5, 16000)))
    blobs = {
        hf_resolve_url(repo, "data/ja_jp/train.tsv"): ("\n".join(rows) + "\n").encode(),
        hf_resolve_url(repo, "data/ja_jp/audio/train.tar.gz"): _tar(members, mode="w:gz"),
    }
    src = fleurs_ja(splits=("train",), fetcher=BytesFetcher(blobs))
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == ["100", "101", "102"]
    assert utts[2].speaker_key == "fleurs_ja/8"
    assert utts[0].text == "生テキスト0"
    assert utts[0].meta["transcription"] == "正規化0"
    assert utts[0].meta["gender"] == "FEMALE"
    rep = src.reports["train"]
    assert rep.ok and rep.expected_seconds == pytest.approx(1.5)
    assert rep.extracted_seconds == pytest.approx(1.5)


def test_tar_tsv_source_is_generic() -> None:
    assert isinstance(fleurs_ja(fetcher=BytesFetcher({})), TarTsvSource)


def test_emilia_positions_count_missing_entries_and_match_start() -> None:
    src, _ = _emilia_fixture(n=6, drop_mp3={2})
    src.accounting = AccountingOptions(max_missing_ratio=0.5)
    shard = "Emilia/JA/JA-B000000.tar"
    full = list(src.iter_utterances(shard=shard))
    positions = [u.meta[SHARD_POSITION_KEY] for u in full]
    assert positions == [0, 1, 3, 4, 5]  # position 2 had no mp3
    for k in (1, 2, 3, 5):
        resumed = list(src.iter_utterances(shard=shard, start=k))
        expected = [u.utt_id for u in full if u.meta[SHARD_POSITION_KEY] >= k]
        assert [u.utt_id for u in resumed] == expected
        assert all(u.meta[SHARD_POSITION_KEY] >= k for u in resumed)


def test_common_voice_positions_with_decode_error_in_middle() -> None:
    repo = "fsicoli/common_voice_17_0"
    rows = [CV_HEADER]
    members = []
    for i in range(5):
        name = f"common_voice_ja_{i}.mp3"
        rows.append(f"spk\t{name}\ts{i}\t文{i}\t2\t0\t\t\t\tja")
        payload = b"broken" if i == 1 else _audio(0.2, 48000, "MP3")
        members.append((f"ja_train_0/{name}", payload))
    blobs = {
        hf_resolve_url(repo, "transcript/ja/train.tsv"): ("\n".join(rows) + "\n").encode(),
        hf_resolve_url(repo, "audio/ja/train/ja_train_0.tar"): _tar(members),
    }
    src = common_voice_ja(
        splits=("train",),
        fetcher=BytesFetcher(blobs),
        tar_lister=lambda split: [f"audio/ja/{split}/ja_{split}_0.tar"],
        accounting=AccountingOptions(max_missing_ratio=0.5),
    )
    full = list(src.iter_utterances(shard="train"))
    assert [u.meta[SHARD_POSITION_KEY] for u in full] == [0, 2, 3, 4]
    resumed = list(src.iter_utterances(shard="train", start=2))
    assert [u.meta[SHARD_POSITION_KEY] for u in resumed] == [2, 3, 4]
    assert resumed[0].utt_id == "common_voice_ja_2"
