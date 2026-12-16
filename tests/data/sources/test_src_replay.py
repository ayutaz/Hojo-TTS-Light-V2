"""Replay sources (EXP-022): Emilia-YODAS EN / ZH, AISHELL-3, LibriTTS-R. No network:
tars and parquet live in memory (BytesFetcher), AISHELL-3 in a temporary directory."""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import IO

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.sources.aishell3 import Aishell3Source, parse_content_line, parse_spk_info
from hojo_jp.data.sources.base import SourceError
from hojo_jp.data.sources.http import BytesFetcher, hf_resolve_url
from hojo_jp.data.sources.stream import EMILIA_SUBSETS, EmiliaSource


def _wav(seconds: float, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.full(int(rate * seconds), 0.1, dtype="float32"), rate, format="WAV")
    return buf.getvalue()


def _tar(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class ReadCounter(io.BytesIO):
    """Stream that records how many bytes the consumer read."""

    def __init__(self, data: bytes, log: list[int]) -> None:
        super().__init__(data)
        self.log = log

    def read(self, size: int | None = -1) -> bytes:
        out = super().read(size)
        self.log.append(len(out))
        return out


class CountingFetcher(BytesFetcher):
    def __init__(self, blobs: dict[str, bytes]) -> None:
        super().__init__(blobs)
        self.read_bytes: list[int] = []

    def open_stream(self, url: str) -> IO[bytes]:
        return ReadCounter(self._blob(url), self.read_bytes)


def _emilia_tar(lang: str, n: int, seconds: float = 2.0) -> bytes:
    members: list[tuple[str, bytes]] = []
    for i in range(n):
        key = f"{lang}_vid{i // 3}_W{i:06d}"
        meta = {
            "_id": key,
            "text": f" sentence {i} ",
            "duration": seconds,
            "speaker": f"{lang}_vid{i // 3}_SPEAKER_00",
            "language": lang.lower(),
            "dnsmos": 3.2,
        }
        members += [(f"{key}.json", json.dumps(meta).encode()), (f"{key}.mp3", _wav(seconds))]
    return _tar(members)


# -- Emilia-YODAS EN / ZH --------------------------------------------------------------------


def test_emilia_subsets_include_en_and_zh() -> None:
    assert EMILIA_SUBSETS["Emilia-YODAS/EN"] == "emilia_yodas_en"
    assert EMILIA_SUBSETS["Emilia-YODAS/ZH"] == "emilia_yodas_zh"


@pytest.mark.parametrize(("subset", "lang"), [("Emilia-YODAS/EN", "en"), ("Emilia-YODAS/ZH", "zh")])
def test_emilia_language_and_speaker(subset: str, lang: str) -> None:
    shard = f"{subset}/{lang.upper()}-B000000.tar"
    repo = "Amphion/Emilia-Dataset"
    fetcher = BytesFetcher({hf_resolve_url(repo, shard): _emilia_tar(lang.upper(), 4)})
    src = EmiliaSource(subset, fetcher=fetcher, repo_id=repo, shard_lister=lambda: [shard])
    utts = list(src.iter_utterances())
    assert len(utts) == 4
    assert {u.meta["language"] for u in utts} == {lang}
    assert utts[0].source == f"emilia_yodas_{lang}"
    assert utts[0].speaker_key == f"emilia_yodas_{lang}/{lang.upper()}_vid0_SPEAKER_00"
    assert utts[0].text_source == "asr"


def test_emilia_language_override_wins_over_json() -> None:
    shard = "Emilia-YODAS/EN/EN-B000000.tar"
    fetcher = BytesFetcher({hf_resolve_url("amphion/Emilia-Dataset", shard): _emilia_tar("XX", 1)})
    src = EmiliaSource("Emilia-YODAS/EN", fetcher=fetcher, shard_lister=lambda: [shard])
    assert next(src.iter_utterances()).meta["language"] == "en"


def test_emilia_max_hours_per_shard_stops_early_and_reads_less() -> None:
    shard = "Emilia-YODAS/EN/EN-B000227.tar"
    blob = _emilia_tar("EN", 30, seconds=2.0)
    full = CountingFetcher({hf_resolve_url("amphion/Emilia-Dataset", shard): blob})
    head = CountingFetcher({hf_resolve_url("amphion/Emilia-Dataset", shard): blob})
    all_utts = list(
        EmiliaSource(
            "Emilia-YODAS/EN", fetcher=full, shard_lister=lambda: [shard]
        ).iter_utterances()
    )
    src = EmiliaSource(
        "Emilia-YODAS/EN",
        fetcher=head,
        shard_lister=lambda: [shard],
        max_hours_per_shard=10.0 / 3600.0,  # 10 s = 5 utterances of 2 s
    )
    some = list(src.iter_utterances())
    assert len(all_utts) == 30 and len(some) == 5
    assert src.reports[shard].partial
    assert sum(head.read_bytes) < 0.5 * sum(full.read_bytes)


def test_emilia_max_hours_must_be_positive() -> None:
    with pytest.raises(ValueError):
        EmiliaSource("Emilia-YODAS/EN", fetcher=BytesFetcher({}), max_hours_per_shard=0)


# -- AISHELL-3 -------------------------------------------------------------------------------


def test_parse_content_line_drops_pinyin() -> None:
    assert parse_content_line("SSB00050001.wav\t广 guang3 州 zhou1 女 nv3 大 da4\n") == (
        "SSB00050001",
        "广州女大",
    )
    assert parse_content_line("SSB00050002.wav  儿 er2 化 hua4 绿 lv4 x") == (
        "SSB00050002",
        "儿化绿x",
    )
    assert parse_content_line("") is None
    assert parse_content_line("SSB00050003.wav") is None


def test_parse_spk_info() -> None:
    text = "# comment\nSSB0005\tA\tfemale\tnorth\nbad line\n"
    assert parse_spk_info(text) == {
        "SSB0005": {"age_group": "A", "gender": "female", "accent": "north"}
    }


def _aishell(root: Path, *, top: bool = True) -> Path:
    base = root / "data_aishell3" if top else root
    lines = {
        "train": [
            ("SSB0005", "SSB00050001", "你 ni3 好 hao3 世 shi4 界 jie4"),
            ("SSB0005", "SSB00050002", "早 zao3 上 shang4 好 hao3"),
            ("SSB0009", "SSB00090001", "谢 xie4 谢 xie4"),
        ],
        "test": [("SSB0011", "SSB00110001", "再 zai4 见 jian4")],
    }
    for split, rows in lines.items():
        (base / split).mkdir(parents=True)
        content = "".join(f"{stem}.wav\t{text}\n" for _, stem, text in rows)
        (base / split / "content.txt").write_text(content, "utf-8")
        for spk, stem, _ in rows:
            wav_dir = base / split / "wav" / spk
            wav_dir.mkdir(parents=True, exist_ok=True)
            if stem != "SSB00050002" or split != "train":
                (wav_dir / f"{stem}.wav").write_bytes(_wav(1.5, 44100))
    (base / "spk-info.txt").write_text("SSB0005\tA\tfemale\tnorth\n", "utf-8")
    return root


def _drain(it: Iterator[object]) -> list[object]:
    return list(it)


def test_aishell3_shards_text_and_meta(tmp_path: Path) -> None:
    src = Aishell3Source(_aishell(tmp_path), accounting={"max_missing_ratio": 0.6})
    assert src.list_shards() == ["SSB0005", "SSB0009", "SSB0011"]
    utts = list(src.iter_utterances(shard="SSB0005"))
    assert [u.text for u in utts] == ["你好世界"]  # the second wav is missing
    u = utts[0]
    assert u.source == "aishell3" and u.speaker_key == "aishell3/SSB0005"
    assert u.sample_rate == 44100 and u.text_source == "manual"
    assert u.meta["language"] == "zh" and u.meta["gender"] == "female"
    assert u.meta["audio_ref"] == "train/wav/SSB0005/SSB00050001.wav"
    assert src.reports["SSB0005"].missing == {"audio_missing": 1}
    test_utts = list(src.iter_utterances(shard="SSB0011"))
    assert test_utts[0].meta["split_orig"] == "test"


def test_aishell3_without_top_dir_and_split_filter(tmp_path: Path) -> None:
    src = Aishell3Source(_aishell(tmp_path, top=False), splits=["test"])
    assert src.list_shards() == ["SSB0011"]
    with pytest.raises(ValueError):
        Aishell3Source(tmp_path, splits=["dev"])


def test_aishell3_missing_root_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SourceError):
        Aishell3Source(tmp_path / "nothing").list_shards()


def test_aishell3_too_many_missing_wavs_fail_the_shard(tmp_path: Path) -> None:
    src = Aishell3Source(_aishell(tmp_path))  # default max_missing_ratio 0.05; 1 of 2 missing
    with pytest.raises(Exception, match="missing"):
        _drain(src.iter_utterances(shard="SSB0005"))


# -- LibriTTS-R ------------------------------------------------------------------------------


def test_libritts_r_preset_reads_parquet_as_english() -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from hojo_jp.data.sources.parquet import PRESETS, ParquetSource

    spec = PRESETS["libritts_r_clean100"]
    assert spec.repo_id == "mythicinfinity/libritts_r"
    shard = "data/train.clean.100/train.clean.100-00000-of-00018.parquet"
    table = pa.table(
        {
            "audio": [{"bytes": _wav(1.0), "path": "a.wav"}, {"bytes": _wav(1.2), "path": "b.wav"}],
            "text_normalized": ["Hello world", "Second one"],
            "text_original": ["Hello, World!", ""],
            "speaker_id": ["19", "26"],
            "path": ["a.wav", "b.wav"],
            "chapter_id": ["198", "495"],
            "id": ["19_198_000000_000000", "26_495_000000_000000"],
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    src = ParquetSource(
        spec,
        fetcher=BytesFetcher({hf_resolve_url(spec.repo_id, shard): buf.getvalue()}),
        shard_lister=lambda: [shard],
    )
    utts = list(src.iter_utterances())
    assert [u.text for u in utts] == ["Hello, World!", "Second one"]  # original first
    assert utts[0].meta["language"] == "en"
    assert utts[0].speaker_key == "libritts_r/19"
    assert utts[0].utt_id == "19_198_000000_000000"
    assert utts[0].text_source == "script"
