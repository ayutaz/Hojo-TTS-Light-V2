"""Phase 2 additions: rule-based ``select``, per-tar shards, CV clip durations. No network."""

from __future__ import annotations

import io
import json
import tarfile
from collections import Counter
from typing import IO, Any

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.sources.base import SHARD_POSITION_KEY
from hojo_jp.data.sources.http import BytesFetcher, hf_resolve_url
from hojo_jp.data.sources.stream import (
    EmiliaSource,
    TarTsvSource,
    common_voice_ja,
    parse_clip_durations,
)

CV_REPO = "fsicoli/common_voice_17_0"
CV_HEADER = (
    "client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes\tage\tgender\taccents\tlocale"
)


def _audio(seconds: float, rate: int, fmt: str = "WAV") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.full(int(rate * seconds), 0.1, dtype="float32"), rate, format=fmt)
    return buf.getvalue()


def _tar(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class CountingFetcher(BytesFetcher):
    def __init__(self, blobs: dict[str, bytes]) -> None:
        super().__init__(blobs)
        self.opened: Counter[str] = Counter()

    def open_stream(self, url: str) -> IO[bytes]:
        self.opened[url] += 1
        return super().open_stream(url)


def _cv(
    n: int, n_tars: int, *, durations: bool = False, **kwargs: Any
) -> tuple[TarTsvSource, CountingFetcher]:
    """``n`` validated rows spread round-robin over ``n_tars`` tars of split "train"."""
    rows = [CV_HEADER]
    tars: dict[int, list[tuple[str, bytes]]] = {t: [] for t in range(n_tars)}
    clip_lines = ["clip\tduration[ms]"]
    for i in range(n):
        name = f"common_voice_ja_{1000 + i}.mp3"
        rows.append(f"spk{i % 3}\t{name}\ts{i}\t文{i}\t{i}\t0\t\tfemale\t\tja")
        tars[i % n_tars].append((f"ja_train/{name}", _audio(0.2, 16000)))
        clip_lines.append(f"{name}\t{1500 + i}")
    blobs = {hf_resolve_url(CV_REPO, "transcript/ja/train.tsv"): ("\n".join(rows) + "\n").encode()}
    for t, members in tars.items():
        blobs[hf_resolve_url(CV_REPO, f"audio/ja/train/ja_train_{t}.tar")] = _tar(members)
    blobs[hf_resolve_url(CV_REPO, "transcript/ja/clip_durations.tsv")] = (
        "\n".join(clip_lines) + "\n"
    ).encode()
    fetcher = CountingFetcher(blobs)
    src = common_voice_ja(
        splits=("train",),
        fetcher=fetcher,
        tar_lister=lambda split: [f"audio/ja/{split}/ja_{split}_{t}.tar" for t in range(n_tars)],
        durations=durations,
        **kwargs,
    )
    return src, fetcher


# ----------------------------------------------------------------- shard_by_tar


def test_shard_by_tar_lists_one_shard_per_tar() -> None:
    src, _ = _cv(6, 3, shard_by_tar=True)
    assert src.list_shards() == [
        "train::audio/ja/train/ja_train_0.tar",
        "train::audio/ja/train/ja_train_1.tar",
        "train::audio/ja/train/ja_train_2.tar",
    ]
    plain, _ = _cv(6, 3)
    assert plain.list_shards() == ["train"]


def test_shard_by_tar_reads_only_its_tar_and_caches_the_tsv() -> None:
    src, fetcher = _cv(6, 3, shard_by_tar=True)
    shards = src.list_shards()
    got = {s: [u.utt_id for u in src.iter_utterances(shard=s)] for s in shards}
    assert got[shards[1]] == ["common_voice_ja_1001", "common_voice_ja_1004"]
    assert sorted(sum(got.values(), [])) == [f"common_voice_ja_{1000 + i}" for i in range(6)]
    # The tsv is fetched once for the three shards; each tar once.
    assert fetcher.opened[hf_resolve_url(CV_REPO, "transcript/ja/train.tsv")] == 1
    for t in range(3):
        assert fetcher.opened[hf_resolve_url(CV_REPO, f"audio/ja/train/ja_train_{t}.tar")] == 1
    # Rows held by other tars are not reported as not_in_tar.
    report = src.reports[shards[0]]
    assert report.missing == {} and report.ok and report.extracted_count == 2
    u = next(src.iter_utterances(shard=shards[2]))
    assert u.meta["split"] == "train" and u.meta["tar"].endswith("ja_train_2.tar")
    assert u.meta[SHARD_POSITION_KEY] == 0


def test_shard_by_tar_resume_start_is_per_tar() -> None:
    src, _ = _cv(6, 2, shard_by_tar=True)
    shard = src.list_shards()[0]
    ids = [u.utt_id for u in src.iter_utterances(shard=shard, start=1)]
    assert ids == ["common_voice_ja_1002", "common_voice_ja_1004"]


# ----------------------------------------------------------------- select rules


def test_tar_tsv_select_rules_skip_rows_without_positions() -> None:
    src, _ = _cv(6, 1, select=[{"field": "up_votes", "min": 3}])
    utts = list(src.iter_utterances())
    assert [u.utt_id for u in utts] == [f"common_voice_ja_{1000 + i}" for i in (3, 4, 5)]
    assert [u.meta[SHARD_POSITION_KEY] for u in utts] == [0, 1, 2]
    # Unselected rows found in the tar are neither "not_in_tsv" nor "not_in_tar".
    assert src.reports["train"].missing == {}
    assert src.reports["train"].expected_count == 3


def test_tar_tsv_select_sees_text_and_seconds() -> None:
    src, _ = _cv(6, 1, durations=True, select={"field": "seconds", "gt": 1.503})
    assert [u.utt_id for u in src.iter_utterances()] == [
        "common_voice_ja_1004",
        "common_voice_ja_1005",
    ]
    src2, _ = _cv(3, 1, select={"field": "text", "in": ["文1"]})
    assert [u.utt_id for u in src2.iter_utterances()] == ["common_voice_ja_1001"]


def test_emilia_select_rules() -> None:
    shard = "Emilia-YODAS/JA/JA-B000000.tar"
    members: list[tuple[str, bytes]] = []
    for i in range(4):
        key = f"JA_B00000_S00000_W{i:06d}"
        meta = {
            "id": key,
            "text": f"t{i}",
            "duration": 0.2,
            "speaker": "S0",
            "dnsmos": 2.5 + i * 0.3,
        }
        members += [
            (f"{key}.json", json.dumps(meta).encode()),
            (f"{key}.mp3", _audio(0.2, 24000, "MP3")),
        ]
    fetcher = BytesFetcher({hf_resolve_url("amphion/Emilia-Dataset", shard): _tar(members)})
    src = EmiliaSource(
        "Emilia-YODAS/JA",
        fetcher=fetcher,
        shard_lister=lambda: [shard],
        select=[{"field": "dnsmos", "min": 3.0}],
    )
    assert [u.utt_id for u in src.iter_utterances()] == [
        "JA_B00000_S00000_W000002",
        "JA_B00000_S00000_W000003",
    ]


def test_parquet_select_rules() -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from hojo_jp.data.sources.parquet import PRESETS, ParquetSource

    n = 5
    struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table(
        {
            "file_id": [f"F{i}" for i in range(n)],
            "audio": pa.array(
                [{"bytes": _audio(0.2, 24000), "path": f"{i}.wav"} for i in range(n)], type=struct
            ),
            "text_scribe": [f"文{i}" for i in range(n)],
            "text_emilia": [f"e{i}" for i in range(n)],
            "duration": [0.2] * n,
            "speaker": ["S0"] * n,
            "dnsmos": [2.0 + 0.4 * i for i in range(n)],
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=2)
    spec = PRESETS["ja_emilia_yodas_266h"]
    shard = "data/train-00000-of-00001.parquet"
    src = ParquetSource(
        spec,
        fetcher=BytesFetcher({hf_resolve_url(spec.repo_id, shard): buf.getvalue()}),
        shard_lister=lambda: [shard],
        select=[{"field": "dnsmos", "min": 3.0}],
    )
    assert [u.utt_id for u in src.iter_utterances()] == ["F3", "F4"]
    assert src.select is not None and callable(src.select)


def test_bad_select_rule_is_rejected() -> None:
    with pytest.raises(ValueError):
        _cv(2, 1, select=[{"field": "up_votes", "bogus": 1}])


# ----------------------------------------------------------------- CV durations


def test_parse_clip_durations() -> None:
    text = "clip\tduration[ms]\na.mp3\t1500\nbad\tx\nclips/b.mp3\t250\n"
    assert parse_clip_durations(io.StringIO(text)) == {"a.mp3": 1.5, "b.mp3": 0.25}


def test_common_voice_durations_fill_expected_seconds_once() -> None:
    src, fetcher = _cv(4, 2, durations=True, shard_by_tar=True)
    entries = src.read_tsv("train")
    assert [e.seconds for e in entries] == pytest.approx([1.5, 1.501, 1.502, 1.503])
    for shard in src.list_shards():
        list(src.iter_utterances(shard=shard))
    assert fetcher.opened[hf_resolve_url(CV_REPO, "transcript/ja/clip_durations.tsv")] == 1
    report = src.reports[src.list_shards()[0]].to_dict()
    assert report["expected_seconds"] == pytest.approx(1.5 + 1.502)
