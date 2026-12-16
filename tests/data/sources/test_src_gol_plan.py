"""gol ingest plan (Phase 2): metadata parsing, deterministic selection, machine split."""

from __future__ import annotations

import csv
import io
import json
import random
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.sources.gol import (
    GolEntry,
    SpeakerSelection,
    build_ingest_plan,
    gol_speaker_hash,
    local_gol_source,
    machine_games,
    read_metadata_groups,
    selection_from_mapping,
    speakers_in_many_games_from_groups,
)

GENERIC = gol_speaker_hash("？？？")


def _groups(
    spec: dict[str, dict[str, list[float]]],
) -> dict[tuple[str, str], list[tuple[str, float]]]:
    """``{game: {speaker: [durations]}}`` -> metadata groups."""
    return {
        (game, spk): [(f"{spk}/{i:05d}.wav", d) for i, d in enumerate(durs)]
        for game, speakers in spec.items()
        for spk, durs in speakers.items()
    }


def _game_id(i: int) -> str:
    return f"{i:032X}"


def _spk(i: int) -> str:
    return f"S{i:031X}"


# --------------------------------------------------------------------------- metadata


def test_read_metadata_groups_handles_quoted_newlines(tmp_path: Path) -> None:
    path = tmp_path / "metadata.tsv"
    g, a, b = _game_id(1), _spk(1), _spk(2)
    rows = [
        ["game_id", "speaker", "text", "file_path", "duration"],
        [g, a, "一行目\n二行目", f"{g}/{a}/x1.wav", "2.5"],
        [g, b, "ふつう", f"{g}/{b}/y1.wav", "1.25"],
        [g, a, "", f"{g}/{a}/x2.wav", ""],
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, delimiter="\t", lineterminator="\n").writerows(rows)
    groups = read_metadata_groups(path)
    assert groups[(g, a)] == [(f"{a}/x1.wav", 2.5), (f"{a}/x2.wav", 0.0)]
    assert groups[(g, b)] == [(f"{b}/y1.wav", 1.25)]


def test_read_metadata_rejects_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "metadata.tsv"
    path.write_text("game_id\tspeaker\ttext\n", encoding="utf-8")
    with pytest.raises(Exception, match="duration|file_path"):
        read_metadata_groups(path)


def test_many_games_hashes_from_groups() -> None:
    groups = _groups({_game_id(i): {"X" * 32: [1.0], _spk(i): [1.0]} for i in range(4)})
    assert speakers_in_many_games_from_groups(groups, min_games=3) == frozenset({"X" * 32})


# --------------------------------------------------------------------------- selection


def test_selection_mapping_roundtrip_and_unknown_keys() -> None:
    sel = SpeakerSelection(
        min_seconds=10.0,
        max_seconds_per_speaker=5.0,
        extra_generic_ids=frozenset({"B", "A"}),
        order="shuffle",
        seed=3,
    )
    data = json.loads(json.dumps(sel.to_mapping()))
    assert data["extra_generic_ids"] == ["A", "B"]
    back = selection_from_mapping(data)
    assert back.to_mapping() == sel.to_mapping()
    assert selection_from_mapping(None).to_mapping() == SpeakerSelection().to_mapping()
    with pytest.raises(ValueError, match="unknown"):
        selection_from_mapping({"min_sec": 1})


def test_shuffle_selection_does_not_depend_on_row_order() -> None:
    sel = SpeakerSelection(max_seconds_per_speaker=10.0, order="shuffle", seed=1)
    entries = [GolEntry("G", "S", f"{i}.wav", "", 1.0, f"S/{i}.wav") for i in range(40)]
    a = {e.member for e in sel.select(entries)}
    shuffled = list(entries)
    random.Random(5).shuffle(shuffled)
    assert {e.member for e in sel.select(shuffled)} == a
    assert len(a) == 10


# --------------------------------------------------------------------------- plan


def _spec() -> dict[str, dict[str, list[float]]]:
    """12 games; speakers with 20-60 s; one generic, one hash in many games."""
    rng = random.Random(0)
    spec: dict[str, dict[str, list[float]]] = {}
    for g in range(12):
        speakers: dict[str, list[float]] = {}
        for s in range(2 + g % 4):
            speakers[_spk(g * 10 + s)] = [rng.uniform(1.0, 3.0) for _ in range(rng.randint(10, 25))]
        speakers[GENERIC] = [2.0] * 30  # generic label: never selected
        speakers["M" * 32] = [2.0] * 30  # in every game: excluded as "many games"
        speakers[_spk(g * 10 + 9)] = [1.0] * 5  # below min_seconds
        spec[_game_id(g)] = speakers
    return spec


def _sizes(spec: dict[str, dict[str, list[float]]]) -> dict[str, int]:
    sizes = {}
    for i, game in enumerate(sorted(spec)):
        if i == 3:  # a split game
            sizes[f"{game}_part1.tar"] = 1_000_000
            sizes[f"{game}_part2.tar"] = 2_000_000
        else:
            sizes[f"{game}.tar"] = 1_000_000 + 250_000 * (i % 5)
    return sizes


def _plan(**kw: object) -> dict:
    spec = _spec()
    args: dict = dict(
        num_machines=3,
        target_input_hours=0.12,
        min_speaker_seconds=15.0,
        max_seconds_per_speaker=12.0,
        many_games_min=5,
        seed=0,
        num_heldout=2,
        heldout_min_speakers=2,
        shard_size=4,
        shard_stride=10,
        revision="abc",
    )
    args.update(kw)
    return build_ingest_plan(_groups(spec), _sizes(spec), **args)


def test_plan_is_deterministic_and_independent_of_row_order() -> None:
    a = _plan()
    groups = _groups(_spec())
    shuffled = {}
    rng = random.Random(9)
    for key in rng.sample(list(groups), len(groups)):
        rows = list(groups[key])
        rng.shuffle(rows)
        shuffled[key] = rows
    b = build_ingest_plan(
        shuffled,
        _sizes(_spec()),
        num_machines=3,
        target_input_hours=0.12,
        min_speaker_seconds=15.0,
        max_seconds_per_speaker=12.0,
        many_games_min=5,
        seed=0,
        num_heldout=2,
        heldout_min_speakers=2,
        shard_size=4,
        shard_stride=10,
        revision="abc",
    )
    assert a == b
    assert a["plan_id"] == _plan()["plan_id"]
    assert _plan(seed=1)["plan_id"] != a["plan_id"]


def test_plan_selection_rules() -> None:
    plan = _plan()
    sel = plan["selection"]
    assert sel["order"] == "shuffle"
    assert "M" * 32 in sel["extra_generic_ids"]
    for g in plan["games"]:
        # per speaker: >= 15 s available, capped near 12 s -> 12..15 s each
        assert 12.0 * g["speakers"] <= g["selected_seconds"] <= 15.1 * g["speakers"]
    totals = plan["totals"]
    assert totals["selected_hours"] >= 0.12
    assert totals["tars_without_metadata"] == []
    # stops right after reaching the target
    last = plan["games"][-1]
    assert totals["selected_hours"] * 3600 - last["selected_seconds"] < 0.12 * 3600


def test_plan_ranks_by_selected_hours_per_byte_and_excludes_heldout() -> None:
    plan = _plan(target_input_hours=100.0)  # take everything
    held = {g["game_id"] for g in plan["heldout"]}
    assert len(held) == 2
    chosen = [g["game_id"] for g in plan["games"]]
    assert not held & set(chosen)
    assert len(chosen) == 10
    eff = [g["selected_seconds"] / g["tar_bytes"] for g in plan["games"]]
    assert eff == sorted(eff, reverse=True)
    split = [g for g in plan["games"] + plan["heldout"] if len(g["tars"]) == 2]
    assert len(split) == 1 and split[0]["tar_bytes"] == 3_000_000


def test_plan_machines_balanced_unique_and_smallest_first() -> None:
    plan = _plan(target_input_hours=100.0)
    games = {g["game_id"]: g for g in plan["games"]}
    seen: list[str] = []
    hours = []
    for m in range(3):
        mine = machine_games(plan, m)
        assert mine[0]["tar_bytes"] == min(g["tar_bytes"] for g in mine)
        assert all(g["machine"] == m for g in mine)
        seen.extend(g["game_id"] for g in mine)
        hours.append(plan["machines"][m]["selected_hours"])
    assert sorted(seen) == sorted(games)
    biggest = max(g["selected_seconds"] for g in games.values()) / 3600
    assert max(hours) - min(hours) <= biggest + 1e-9
    bases = [g["shard_base"] for g in games.values()]
    assert len(set(bases)) == len(bases) and all(b % 10 == 0 for b in bases)
    with pytest.raises(ValueError):
        machine_games(plan, 3)


def test_plan_fails_when_a_game_needs_more_shards_than_the_stride() -> None:
    with pytest.raises(ValueError, match="shard_stride"):
        _plan(target_input_hours=100.0, shard_size=1, shard_stride=3)


def test_tar_without_metadata_is_reported() -> None:
    spec = _spec()
    sizes = _sizes(spec) | {f"{'F' * 32}.tar": 5}
    plan = build_ingest_plan(_groups(spec), sizes, num_machines=1, num_heldout=0)
    assert plan["totals"]["tars_without_metadata"] == ["F" * 32]


# --------------------------------------------------------------------------- plan vs tar


def _wav(seconds: float) -> bytes:
    buf = io.BytesIO()
    t = np.arange(int(8000 * seconds)) / 8000
    sf.write(buf, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 8000, format="WAV")
    return buf.getvalue()


def test_plan_selection_matches_what_the_tar_source_yields(tmp_path: Path) -> None:
    """The plan (from metadata.tsv) and the ingest (from the tar's index.json, in another
    row order) pick exactly the same utterances."""
    game = _game_id(7)
    speakers = {_spk(1): [0.5] * 12, _spk(2): [0.25] * 30, _spk(3): [0.5] * 3, GENERIC: [0.5] * 9}
    groups = _groups({game: speakers})
    plan = build_ingest_plan(
        groups,
        {f"{game}.tar": 10},
        num_machines=1,
        min_speaker_seconds=2.0,
        max_seconds_per_speaker=2.5,
        num_heldout=0,
        shard_size=4,
    )
    entries = [
        GolEntry(game, spk, m.split("/")[1], "", d, m)
        for (_, spk), rows in groups.items()
        for m, d in rows
    ]
    expected = {e.member for e in selection_from_mapping(plan["selection"]).select(entries)}
    assert len(expected) == plan["games"][0]["selected_count"] == 15
    files: dict[str, bytes] = {}
    index = []
    for (_, spk), rows in groups.items():
        for member, dur in rows:
            files[member] = _wav(dur)
            index.append(
                {
                    "Speaker": spk,
                    "Text": "テスト",
                    "FilePath": member.split("/")[1],
                    "Duration": dur,
                }
            )
    random.Random(3).shuffle(index)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, payload in [("index.json", json.dumps(index).encode()), *files.items()]:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    (tmp_path / "tars").mkdir()
    (tmp_path / "tars" / f"{game}.tar").write_bytes(buf.getvalue())
    src = local_gol_source(tmp_path / "tars", tmp_path / "index", selection=plan["selection"])
    utts = list(src.iter_utterances(shard=game))
    assert {u.utt_id.split(":", 2)[2] for u in utts} == expected
    assert {u.meta["speaker_hash"] for u in utts} == {_spk(1), _spk(2)}
    assert src.reports[game].ok
