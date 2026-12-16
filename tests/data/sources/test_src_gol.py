"""gol-dataset adapter: Range-based tar offset index, speaker selection, accounting.

Fixtures are tiny tars built in the test (same layout as the real data: ``index.json``
first, then ``<speaker_hash>/<file>.wav`` grouped by speaker, PAX headers per member).
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.sources.accounting import AccountingOptions, IncompleteShardError
from hojo_jp.data.sources.cursor import CursorStore, iter_resumable
from hojo_jp.data.sources.gol import (
    GolIndexCache,
    GolSource,
    GolTarIndex,
    SpeakerSelection,
    build_tar_index,
    game_id_of,
    gol_speaker_hash,
    scan_tar_members,
    scan_tar_members_parallel,
    speakers_in_many_games,
)
from hojo_jp.data.sources.http import BytesFetcher

RATE = 44100
GAME = "A" * 32
SPLIT = "B" * 32
ALICE = "1" * 32
BOB = "2" * 32
GENERIC = gol_speaker_hash("？？？")


def _wav(seconds: float, value: float = 0.1, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(
        buf,
        np.full(int(rate * seconds), value, dtype=np.float32),
        rate,
        subtype="PCM_32",
        format="WAV",
    )
    return buf.getvalue()


def _tar(
    files: dict[str, bytes],
    index: list[dict[str, object]] | None,
    fmt: int = tarfile.PAX_FORMAT,
    pax_mtime: bool = True,
) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=fmt) as tar:
        members: list[tuple[str, bytes]] = []
        if index is not None:
            members.append(("index.json", json.dumps(index, ensure_ascii=False).encode()))
        members.extend(files.items())
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            if pax_mtime and fmt == tarfile.PAX_FORMAT:
                info.pax_headers = {"mtime": "1750895610.8846686"}
            tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _entry(speaker: str, name: str, seconds: float, text: str = "こんにちは") -> dict[str, object]:
    return {"Speaker": speaker, "Text": text, "FilePath": name, "Duration": seconds}


def _game(spec: dict[str, list[float]]) -> tuple[dict[str, bytes], list[dict[str, object]]]:
    files: dict[str, bytes] = {}
    index: list[dict[str, object]] = []
    for speaker, durations in spec.items():
        for i, seconds in enumerate(durations):
            name = f"{i:07d}.wav"
            files[f"{speaker}/{name}"] = _wav(seconds)
            index.append(_entry(speaker, name, seconds, text=f"{speaker[:1]}-{i}"))
    return files, index


def _url(name: str) -> str:
    return f"mem://{name}"


def _source(tmp_path: Path, blobs: dict[str, bytes], **kwargs: object) -> GolSource:
    fetcher = BytesFetcher({_url(k): v for k, v in blobs.items()})
    return GolSource(
        tmp_path / "index",
        fetcher=fetcher,
        tar_names=sorted(blobs),
        url_for=_url,
        **kwargs,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- scanning


@pytest.mark.parametrize("fmt", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT, tarfile.USTAR_FORMAT])
def test_scan_matches_tarfile(fmt: int) -> None:
    long_dir = "d" * 120 if fmt != tarfile.USTAR_FORMAT else "d" * 40
    files = {f"{long_dir}/{i}.wav": bytes([i]) * (100 + 700 * i) for i in range(6)}
    blob = _tar(files, [], fmt=fmt)
    fetcher = BytesFetcher({"mem://t": blob})
    members = list(scan_tar_members(fetcher, "mem://t", len(blob)))
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        expected = [(m.name, m.offset_data, m.size) for m in tar.getmembers()]
    assert [(m.name, m.offset, m.size) for m in members] == expected


@pytest.mark.parametrize("fmt", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT, tarfile.USTAR_FORMAT])
def test_parallel_scan_matches_sequential(fmt: int) -> None:
    files = {f"spk{i % 3}/{i:04d}.wav": bytes([i % 251]) * (300 + 977 * (i % 7)) for i in range(60)}
    blob = _tar(files, [], fmt=fmt)
    fetcher = BytesFetcher({"mem://t": blob})
    sequential = list(scan_tar_members(fetcher, "mem://t", len(blob)))
    parallel = scan_tar_members_parallel(
        fetcher, "mem://t", len(blob), workers=4, min_region_bytes=4096, probe_bytes=2048
    )
    assert parallel == sequential


def test_parallel_scan_merges_regions_without_headers() -> None:
    # One huge member: most region starts fall inside its data and find no header.
    files = {"a/0.wav": b"x" * 100, "a/big.wav": b"\1" * 200_000, "a/2.wav": b"y" * 100}
    blob = _tar(files, [])
    fetcher = BytesFetcher({"mem://t": blob})
    parallel = scan_tar_members_parallel(
        fetcher, "mem://t", len(blob), workers=8, min_region_bytes=4096, probe_bytes=1024
    )
    assert [m.name for m in parallel] == ["index.json", "a/0.wav", "a/big.wav", "a/2.wav"]


def test_fake_header_bytes_in_data_are_not_trusted() -> None:
    # A member whose payload contains a valid-looking tar header must not desync the scan:
    # the region walker before it must land exactly on the boundary, else it is merged.
    inner = io.BytesIO()
    with tarfile.open(fileobj=inner, mode="w", format=tarfile.USTAR_FORMAT) as t:
        info = tarfile.TarInfo("fake/evil.wav")
        info.size = 10
        t.addfile(info, io.BytesIO(b"z" * 10))
    payload = (b"\0" * 512 + inner.getvalue()) * 40
    files = {"a/0.wav": b"x" * 100, "a/1.wav": payload, "a/2.wav": b"y" * 100}
    blob = _tar(files, [], fmt=tarfile.USTAR_FORMAT)
    fetcher = BytesFetcher({"mem://t": blob})
    parallel = scan_tar_members_parallel(
        fetcher, "mem://t", len(blob), workers=8, min_region_bytes=8192, probe_bytes=4096
    )
    assert [m.name for m in parallel] == ["index.json", "a/0.wav", "a/1.wav", "a/2.wav"]


def test_scan_reads_only_headers() -> None:
    files, index = _game({ALICE: [1.0] * 8})
    blob = _tar(files, index)
    fetcher = BytesFetcher({"mem://t": blob})
    built = build_tar_index(fetcher, "mem://t", tar_name="t.tar")
    assert len(built.members) == 8 and len(built.entries) == 8  # index.json not a member
    # One request per member (PAX header + real header in the same window), plus the
    # size probe, the index.json header and its body.
    assert fetcher.stats.requests <= len(built.members) + 3
    assert fetcher.stats.bytes < len(blob) // 20


def test_index_roundtrip_and_cache(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0, 2.0], BOB: [0.5]})
    blob = _tar(files, index)
    fetcher = BytesFetcher({_url(f"{GAME}.tar"): blob})
    cache = GolIndexCache(tmp_path, fetcher=fetcher, url_for=_url)
    first = cache.get(f"{GAME}.tar")
    requests_after_build = fetcher.stats.requests
    again = GolIndexCache(tmp_path, fetcher=fetcher, url_for=_url).get(f"{GAME}.tar")
    assert fetcher.stats.requests == requests_after_build  # reused from disk
    assert again.members == first.members
    assert again.entries == first.entries
    assert again.game_id == GAME
    loaded = GolTarIndex.load(cache.path_for(f"{GAME}.tar"))
    assert len(loaded.entries) == 3


def test_game_id_of_parts() -> None:
    assert game_id_of(f"{GAME}_part2.tar") == GAME
    assert game_id_of(f"{GAME}.tar") == GAME


# --------------------------------------------------------------------------- iteration


def test_iterates_selected_speakers_with_audio(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0, 1.5, 2.0], BOB: [0.5, 0.25]})
    src = _source(tmp_path, {f"{GAME}.tar": _tar(files, index)})
    assert src.list_shards() == [GAME]
    utts = list(src.iter_utterances(shard=GAME))
    assert len(utts) == 5
    first = utts[0]
    assert first.source == "gol"
    assert first.speaker_key == f"gol/{GAME}/{ALICE}"
    assert first.sample_rate == RATE
    assert first.audio.dtype == np.float32
    assert abs(first.duration - 1.0) < 1e-3
    assert np.allclose(first.audio[:10], 0.1, atol=1e-4)
    assert first.text == "1-0" and first.text_source == "script"
    assert first.utt_id == f"gol:{GAME}:{ALICE}/0000000.wav"
    assert first.meta["index_duration"] == 1.0
    report = src.reports[GAME]
    assert report.ok and report.expected_count == 5 and report.extracted_count == 5


def test_range_requests_are_coalesced(tmp_path: Path) -> None:
    files, index = _game({ALICE: [0.5] * 10})
    src = _source(tmp_path, {f"{GAME}.tar": _tar(files, index)})
    src.index(GAME)
    before = src.fetcher.stats.requests
    assert len(list(src.iter_utterances(shard=GAME))) == 10
    assert src.fetcher.stats.requests - before == 1


def test_speaker_selection_min_cap_generic(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0] * 6, BOB: [0.5, 0.5], GENERIC: [1.0] * 3})
    sel = SpeakerSelection(min_seconds=1.5, max_seconds_per_speaker=3.0)
    src = _source(tmp_path, {f"{GAME}.tar": _tar(files, index)}, selection=sel)
    utts = list(src.iter_utterances(shard=GAME))
    by_spk: dict[str, int] = {}
    for u in utts:
        by_spk[u.speaker_key] = by_spk.get(u.speaker_key, 0) + 1
    # Bob has 1.0 s < 1.5 s; the generic "？？？" speaker is excluded; Alice capped at 3 s.
    assert by_spk == {f"gol/{GAME}/{ALICE}": 3}
    assert src.reports[GAME].ok


def test_generic_speaker_kept_but_flagged(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0], GENERIC: [1.0]})
    src = _source(
        tmp_path,
        {f"{GAME}.tar": _tar(files, index)},
        selection=SpeakerSelection(exclude_generic=False),
    )
    flags = {u.speaker_key.rsplit("/", 1)[1]: u.is_generic_speaker for u in src.iter_utterances()}
    assert flags == {ALICE: False, GENERIC: True}


def test_extra_generic_ids_and_allowlist(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0], BOB: [1.0]})
    blobs = {f"{GAME}.tar": _tar(files, index)}
    src = _source(tmp_path, blobs, selection=SpeakerSelection(extra_generic_ids=frozenset({BOB})))
    assert [u.speaker_key for u in src.iter_utterances()] == [f"gol/{GAME}/{ALICE}"]
    src2 = _source(
        tmp_path, blobs, selection=SpeakerSelection(speakers=frozenset({f"{GAME}/{BOB}"}))
    )
    assert [u.speaker_key for u in src2.iter_utterances()] == [f"gol/{GAME}/{BOB}"]


def test_speakers_in_many_games(tmp_path: Path) -> None:
    csv_path = tmp_path / "gol_speakers.csv"
    csv_path.write_text(
        f"G1/{ALICE},10,1.0\nG2/{ALICE},10,1.0\nG3/{ALICE},10,1.0\nG1/{BOB},5,0.5\n",
        encoding="utf-8",
    )
    assert speakers_in_many_games(csv_path, min_games=3) == frozenset({ALICE})


# --------------------------------------------------------------------------- split games / accounting


def test_split_game_reads_all_parts(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0] * 4, BOB: [1.0] * 4})
    names = sorted(files)
    part1 = {k: files[k] for k in names[:5]}
    part2 = {k: files[k] for k in names[5:]}
    # Like the real data, both parts carry an index.json (here: the full one).
    blobs = {f"{SPLIT}_part1.tar": _tar(part1, index), f"{SPLIT}_part2.tar": _tar(part2, index)}
    src = _source(tmp_path, blobs)
    assert src.list_shards() == [SPLIT]
    utts = list(src.iter_utterances(shard=SPLIT))
    assert len(utts) == 8  # nothing silently dropped
    assert len({u.utt_id for u in utts}) == 8
    report = src.reports[SPLIT]
    assert report.ok and report.expected_count == 8 and report.extracted_count == 8


def test_missing_part_fails_loudly(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0] * 10})
    names = sorted(files)
    # Only part1 is present: 7 of 10 indexed files are absent.
    blobs = {f"{SPLIT}_part1.tar": _tar({k: files[k] for k in names[:3]}, index)}
    report_path = tmp_path / "reports.jsonl"
    src = _source(tmp_path, blobs, accounting=AccountingOptions(report_path=report_path))
    with pytest.raises(IncompleteShardError):
        list(src.iter_utterances(shard=SPLIT))
    row = json.loads(report_path.read_text().splitlines()[-1])
    assert row["missing"]["member_not_in_tar"] == 7
    assert row["extracted_count"] == 3


def test_few_missing_members_warn(tmp_path: Path) -> None:
    files, index = _game({ALICE: [0.2] * 100})
    del files[f"{ALICE}/0000050.wav"]
    src = _source(
        tmp_path,
        {f"{GAME}.tar": _tar(files, index)},
        accounting=AccountingOptions(max_missing_ratio=0.05),
    )
    assert len(list(src.iter_utterances())) == 99
    report = src.reports[GAME]
    assert report.ok and report.missing == {"member_not_in_tar": 1}
    assert report.warnings


def test_orphan_members_are_reported(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0, 1.0]})
    files[f"{BOB}/9999999.wav"] = _wav(1.0)  # in the tar but not in index.json
    src = _source(tmp_path, {f"{GAME}.tar": _tar(files, index)})
    list(src.iter_utterances())
    assert any("not in index.json" in w for w in src.reports[GAME].warnings)


def test_index_duration_mismatch_warns(tmp_path: Path) -> None:
    files, index = _game({ALICE: [1.0] * 4})
    for entry in index:
        entry["Duration"] = 2.0  # index claims twice the real length
    src = _source(tmp_path, {f"{GAME}.tar": _tar(files, index)})
    list(src.iter_utterances())
    assert any("seconds" in w for w in src.reports[GAME].warnings)


# --------------------------------------------------------------------------- resume / limit


def test_start_and_limit(tmp_path: Path) -> None:
    files, index = _game({ALICE: [0.5] * 6})
    src = _source(tmp_path, {f"{GAME}.tar": _tar(files, index)})
    ids = [u.utt_id for u in src.iter_utterances(shard=GAME)]
    assert [u.utt_id for u in src.iter_utterances(shard=GAME, start=4)] == ids[4:]
    assert [u.utt_id for u in src.iter_utterances(shard=GAME, limit=2)] == ids[:2]
    assert src.reports[GAME].partial


def test_resume_with_cursor(tmp_path: Path) -> None:
    files, index = _game({ALICE: [0.5] * 5})
    blobs = {f"{GAME}.tar": _tar(files, index)}
    store = CursorStore(tmp_path / "cursor.json")
    got = []
    for _shard, _pos, utt in iter_resumable(_source(tmp_path, blobs), store, source_name="gol"):
        got.append(utt.utt_id)
        if len(got) == 3:
            break
    rest = [
        u.utt_id
        for _, _, u in iter_resumable(
            _source(tmp_path, blobs), CursorStore(tmp_path / "cursor.json"), source_name="gol"
        )
    ]
    assert got[:2] + rest == [u.utt_id for u in _source(tmp_path, blobs).iter_utterances()]


def test_positions_survive_missing_members(tmp_path: Path) -> None:
    files, index = _game({ALICE: [0.2] * 100})
    files[f"{ALICE}/0000001.wav"] = b"not a wav file at all"
    blobs = {f"{GAME}.tar": _tar(files, index)}
    opts = AccountingOptions(max_missing_ratio=0.05)
    src = _source(tmp_path, blobs, accounting=opts)
    utts = list(src.iter_utterances())
    assert src.reports[GAME].missing == {"decode_error": 1}
    positions = [u.meta["shard_position"] for u in utts]
    assert positions[:3] == [0, 2, 3]  # position 1 failed to decode
    resumed = list(_source(tmp_path, blobs, accounting=opts).iter_utterances(start=3))
    assert resumed[0].utt_id == utts[2].utt_id
    store = CursorStore(tmp_path / "c.json")
    for _shard, pos, utt in iter_resumable(
        _source(tmp_path, blobs, accounting=opts), store, source_name="gol"
    ):
        assert pos == utt.meta["shard_position"]
        if pos == 5:
            break
    again = [
        u.utt_id
        for _, _, u in iter_resumable(
            _source(tmp_path, blobs, accounting=opts),
            CursorStore(tmp_path / "c.json"),
            source_name="gol",
        )
    ]
    assert again[0] == f"gol:{GAME}:{ALICE}/0000005.wav"


def test_index_built_with_parallel_scan_is_identical(tmp_path: Path) -> None:
    files, index = _game({ALICE: [0.3] * 12, BOB: [0.2] * 9})
    blob = _tar(files, index)
    fetcher = BytesFetcher({"mem://t": blob})
    one = build_tar_index(fetcher, "mem://t", tar_name="t.tar")
    many = build_tar_index(fetcher, "mem://t", tar_name="t.tar", workers=4, region_bytes=8192)
    assert many.members == one.members and many.entries == one.entries


# --------------------------------------------------------------------------- local tars


def test_local_source_reads_downloaded_tars(tmp_path: Path) -> None:
    from hojo_jp.data.sources.gol import local_gol_source

    files, index = _game({ALICE: [1.0, 1.5], BOB: [0.5]})
    tar_dir = tmp_path / "tars"
    tar_dir.mkdir()
    (tar_dir / f"{GAME}.tar").write_bytes(_tar(files, index))
    (tar_dir / "notes.txt").write_text("not a tar")
    src = local_gol_source(tar_dir, tmp_path / "index")
    assert src.list_shards() == [GAME]
    utts = list(src.iter_utterances(shard=GAME))
    assert len(utts) == 3
    assert utts[0].utt_id == f"gol:{GAME}:{ALICE}/0000000.wav"
    assert src.reports[GAME].ok


def test_local_source_rejects_missing_dir(tmp_path: Path) -> None:
    from hojo_jp.data.sources.gol import local_gol_source

    with pytest.raises(FileNotFoundError):
        local_gol_source(tmp_path / "nope", tmp_path / "index")
