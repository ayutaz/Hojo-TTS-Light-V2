"""Tests for merging pipeline outputs (hojo_jp.data.merge) and the merged postprocess."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.data import merge as M
from hojo_jp.data.pipeline.types import Item
from hojo_jp.data.pipeline.writer import DatasetWriter, read_jsonl

LATENT_META = {"vae_checkpoint_sha256": "vae", "preprocessing_version": "hojo-p2"}
SPEAKER_META = {"speaker_encoder_sha256": "ecapa", "preprocessing_version": "hojo-p2"}


def voice(index: int, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    v = np.zeros(256, dtype=np.float32)
    v[index] = 1.0
    if noise:
        v += np.random.default_rng(seed).normal(0, noise, 256).astype(np.float32)
    return v / np.linalg.norm(v)


def make_item(
    source: str,
    uid: str,
    speaker: str,
    *,
    text: str,
    seconds: float,
    emb: np.ndarray,
    sha: str | None = None,
    asr: str | None = None,
    game: str | None = None,
    analysis: bool = False,
) -> Item:
    meta: dict[str, Any] = {"utterance_id": uid, "source_shard": f"{source}.tar"}
    if game:
        meta["game_id"] = game
    item = Item(
        source=source,
        utt_id=uid,
        speaker_key=speaker,
        text=text,
        text_source="script",
        audio=np.zeros(1, dtype=np.float32),
        sample_rate=24000,
        meta=meta,
        orig_sample_rate=24000,
        orig_num_samples=int(seconds * 24000),
    )
    item.released_num_samples = int(seconds * 24000)
    item.audio_sha256 = sha or f"sha-{uid}"
    item.asr_text = asr
    item.reading = text
    item.text_analysis = {"schema": 1, "tokens": []} if analysis else None
    item.latent = np.full((max(1, int(seconds * 12.5)), 64), hash(uid) % 7, dtype=np.float32)
    item.speaker_embedding = emb
    item.set_metric("quality", "dnsmos_ovrl", 3.0)
    return item


def write_output(
    root: Path, shards: list[list[Item]], *, latent_meta: dict[str, Any] | None = None
) -> Path:
    writer = DatasetWriter(root, latent_meta=latent_meta or LATENT_META, speaker_meta=SPEAKER_META)
    for shard, items in enumerate(shards):
        writer.write_shard(shard, items, timings={}, wall_sec=0.1)
    return root


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    """gol on two machines (games g1..g4), moe (one copy of a gol line) and jsut."""
    gol0 = [
        [
            make_item(
                "gol",
                f"gol:g1:a{i}",
                "g1/alice",
                text=f"台詞{i}",
                seconds=2 + i * 0.1,
                emb=voice(1, 0.01, i),
                game="g1",
            )
            for i in range(4)
        ]
        + [
            make_item(
                "gol",
                f"gol:g1:b{i}",
                "g1/bob",
                text=f"せりふ{i}",
                seconds=3 + i * 0.1,
                emb=voice(2, 0.01, i),
                game="g1",
                asr="こんにちは世界" if i == 0 else None,
            )
            for i in range(3)
        ],
        [
            make_item(
                "gol",
                f"gol:g2:c{i}",
                "g2/carol",
                text=f"文{i}",
                seconds=2.5 + i * 0.1,
                emb=voice(3, 0.01, i),
                game="g2",
            )
            for i in range(4)
        ],
    ]
    gol1 = [
        [
            make_item(
                "gol",
                f"gol:g3:d{i}",
                "g3/dave",
                text=f"行{i}",
                seconds=2.2 + i * 0.1,
                emb=voice(4, 0.01, i),
                game="g3",
            )
            for i in range(4)
        ]
        # same voice actor as g1/alice (voice 1) in another game
        + [
            make_item(
                "gol",
                f"gol:g3:e{i}",
                "g3/eve",
                text=f"言葉{i}",
                seconds=2.1 + i * 0.1,
                emb=voice(1, 0.01, 100 + i),
                game="g3",
            )
            for i in range(3)
        ],
        [
            make_item(
                "gol",
                f"gol:g4:f{i}",
                "g4/frank",
                text=f"会話{i}",
                seconds=2.4 + i * 0.1,
                emb=voice(5, 0.01, i),
                game="g4",
            )
            for i in range(4)
        ],
    ]
    moe = [
        [
            # copy of gol:g1:b0 with a different (ASR) transcript but the same ASR text
            make_item(
                "moe",
                "moe:x:0",
                "chara1",
                text="今日は世界",
                seconds=3.0,
                emb=voice(2, 0.0),
                asr="こんにちは、世界",
            ),
        ]
        + [
            make_item(
                "moe",
                f"moe:y:{i}",
                "chara2",
                text=f"萌え{i}",
                seconds=2 + i * 0.2,
                emb=voice(6, 0.01, i),
            )
            for i in range(4)
        ]
    ]
    jsut = [
        [
            make_item(
                "jsut",
                f"jsut:{i}",
                "jsut",
                text=f"読み上げ{i}",
                seconds=4.0,
                emb=voice(7, 0.01, i),
                analysis=True,
            )
            for i in range(5)
        ]
    ]
    return {
        "gol-m0": write_output(tmp_path / "p2" / "gol-m0", gol0),
        "gol-m1": write_output(tmp_path / "p2" / "gol-m1", gol1),
        "moe": write_output(tmp_path / "p2" / "moe", moe),
        "jsut": write_output(tmp_path / "p2" / "jsut", jsut),
    }


def specs(inputs: dict[str, Path]) -> list[str]:
    return [
        f"gol={inputs['gol-m0']}",
        f"gol={inputs['gol-m1']}",
        str(inputs["moe"]),
        f"jsut={inputs['jsut']}",
    ]


# ---------------------------------------------------------------- merge


def test_parse_input() -> None:
    assert M.parse_input("gol=/a/b") == M.MergeInput(Path("/a/b"), "gol")
    assert M.parse_input("/a/b") == M.MergeInput(Path("/a/b"), None)
    assert M.parse_input("/a/x=y").source is None  # "=" inside a path is not a name


def test_merge_renumbers_shards_and_links_stores(tmp_path: Path, inputs: dict[str, Path]) -> None:
    out = tmp_path / "merged"
    manifest = M.merge(out, specs(inputs))

    assert manifest["format"] == M.MERGED_FORMAT
    assert manifest["shards"] == 6
    assert manifest["link"]["used"] == {"hardlink": 6 * 3}  # 2 stores + records per shard
    assert manifest["by_source"]["gol"]["utterances"] == 22
    assert manifest["by_source"]["moe"]["utterances"] == 5
    assert manifest["by_source"]["jsut"]["utterances"] == 5
    assert sorted(p.name for p in (out / "shards").glob("*.done.json")) == [
        f"shard-{i:05d}.done.json" for i in range(6)
    ]
    # shard 2 is gol-m1 shard 0
    assert os.path.samefile(
        out / "latents" / "shard-00002.bin", inputs["gol-m1"] / "latents" / "shard-00000.bin"
    )
    rows = read_jsonl(out / "manifest" / "shard-00002.jsonl")
    assert {r["source"] for r in rows} == {"gol"}
    assert {r["merge_input"] for r in rows} == {"p2/gol-m1"}
    assert {(r["orig_shard"], r["shard"]) for r in rows} == {(0, 2)}
    marker = json.loads((out / "shards" / "shard-00002.done.json").read_text())
    assert marker["shard"] == 2 and marker["merged_from"]["shard"] == 0
    # moe kept its dataset_id as source
    assert {r["source"] for r in read_jsonl(out / "manifest" / "shard-00004.jsonl")} == {"moe"}
    # only rows with a Mecari analysis are carried into text/ (jsut here)
    assert [p.name for p in (out / "text").glob("*.jsonl")] == ["shard-00005.jsonl"]

    from hojo_jp.train.datasets import ShardStore, load_pipeline_rows

    merged = ShardStore(out / "latents")
    original = ShardStore(inputs["gol-m1"] / "latents")
    assert len(merged) == 32
    np.testing.assert_array_equal(merged.read("gol:g3:d1"), original.read("gol:g3:d1"))
    assert ShardStore(out / "speaker").read("moe:x:0").shape == (1, 256)
    loaded = load_pipeline_rows(out)
    assert len(loaded) == 32
    assert sum(1 for r in loaded if r.get("analysis") is not None) == 5


def test_merge_duplicate_ids(tmp_path: Path, inputs: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="utterance ids occur in more than one"):
        M.merge(tmp_path / "m", [str(inputs["moe"]), str(inputs["moe"])])
    manifest = M.merge(
        tmp_path / "m2", [str(inputs["moe"]), str(inputs["moe"])], duplicate_ids="keep-first"
    )
    assert manifest["duplicate_ids_skipped"] == 5
    assert manifest["utterances"] == 5
    assert (tmp_path / "m2" / "latents" / "shard-00001.idx").read_text() == ""
    from hojo_jp.train.datasets import ShardStore

    assert ShardStore(tmp_path / "m2" / "latents").index["moe:x:0"][0] == 0


def test_merge_rejects_different_vae(tmp_path: Path, inputs: dict[str, Path]) -> None:
    other = write_output(
        tmp_path / "other",
        [[make_item("cv", "cv:1", "s", text="あ", seconds=2, emb=voice(9))]],
        latent_meta={"vae_checkpoint_sha256": "other", "preprocessing_version": "hojo-p2"},
    )
    with pytest.raises(ValueError, match="vae_checkpoint_sha256"):
        M.merge(tmp_path / "m", [str(inputs["moe"]), str(other)])


def test_merge_refuses_existing_output_without_force(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    out = tmp_path / "m"
    M.merge(out, [str(inputs["moe"])])
    (out / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        M.merge(out, [str(inputs["jsut"])])
    M.merge(out, [str(inputs["jsut"])], force=True)
    assert (out / "keep.txt").is_file()  # only the managed outputs are replaced
    assert [r["source"] for r in read_jsonl(out / "manifest" / "shard-00000.jsonl")][0] == "jsut"
    # the old merge's hard links went away, the input stays intact
    assert len(read_jsonl(inputs["moe"] / "manifest" / "shard-00000.jsonl")) == 5
    with pytest.raises(ValueError, match="also an input"):
        M.merge(inputs["moe"], [str(inputs["moe"])], force=True)


def test_merge_falls_back_to_symlinks_across_devices(
    tmp_path: Path, inputs: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_link(src: Any, dst: Any) -> None:
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(M.os, "link", no_link)
    manifest = M.merge(tmp_path / "m", [str(inputs["moe"])])
    assert manifest["link"]["used"] == {"symlink": 3}
    assert (tmp_path / "m" / "latents" / "shard-00000.bin").is_symlink()
    with pytest.raises(OSError):
        M.merge(tmp_path / "m2", [str(inputs["moe"])], link="hardlink")
    manifest = M.merge(tmp_path / "m3", [str(inputs["moe"])], link="copy")
    assert manifest["link"]["used"] == {"copy": 3}
    from hojo_jp.train.datasets import ShardStore

    assert ShardStore(tmp_path / "m" / "latents").read("moe:y:1").shape[1] == 64


# ---------------------------------------------------------------- postprocess of the merge


def test_merged_postprocess_dedups_across_sources_and_holds_out_games(
    tmp_path: Path, inputs: dict[str, Path]
) -> None:
    from hojo_jp.data.pipeline.postprocess import postprocess

    out = tmp_path / "merged"
    M.merge(out, specs(inputs))
    settings = json.loads(json.dumps(M.DEFAULT_POSTPROCESS))
    settings["ratios"] = {"train": 0.6, "val": 0.2, "test": 0.2}
    settings["pin"] = [{"source": "jsut", "split": "test"}]
    report = postprocess(out, settings)
    rows = {r["utterance_id"]: r for r in read_jsonl(out / "splits" / "assignments.jsonl")}

    # moe copy of a gol line: different text, same ASR text, same voice and length
    dup = {k for k, r in rows.items() if r["excluded"] == "audio_near"}
    assert len(dup) == 1
    pair = {next(iter(dup)), rows[next(iter(dup))]["duplicate_of"]}
    assert pair == {"moe:x:0", "gol:g1:b0"}
    assert report["summary"]["dedup_cross_source"] == 1
    assert report["dedup_cross_source_speakers"][0]["utterances"] == 1

    # one game -> one split; g1 and g3 share a voice actor -> also one split
    def splits_of(prefix: str) -> set[Any]:
        return {r["split"] for k, r in rows.items() if k.startswith(prefix) and not r["excluded"]}

    for game in ("gol:g1:", "gol:g2:", "gol:g3:", "gol:g4:"):
        assert len(splits_of(game)) == 1, game
    assert splits_of("gol:g1:") == splits_of("gol:g3:")
    assert splits_of("jsut:") == {"test"}
    assert report["summary"]["leakage_ok"] is True
    assert report["summary"]["by_source"]["jsut"]["splits"] == {"test": 5}
    assert {r["source"] for r in rows.values()} == {"gol", "moe", "jsut"}

    from hojo_jp.train.datasets import load_pipeline_rows

    loaded = {r["utterance_id"]: r for r in load_pipeline_rows(out)}
    assert loaded["jsut:0"]["split"] == "test" and loaded["jsut:0"]["source"] == "jsut"


def test_pin_conflict_is_an_error(tmp_path: Path, inputs: dict[str, Path]) -> None:
    from hojo_jp.data.pipeline.postprocess import postprocess

    out = tmp_path / "merged"
    M.merge(out, specs(inputs))
    settings = dict(M.DEFAULT_POSTPROCESS)
    # g1 and g3 are one split group (shared voice): pinning them apart must fail
    settings["pin"] = [
        {"source": "gol", "field": "game_id", "values": ["g1"], "split": "test"},
        {"source": "gol", "field": "game_id", "values": ["g3"], "split": "val"},
    ]
    with pytest.raises(ValueError, match="two splits"):
        postprocess(out, settings)
    with pytest.raises(ValueError, match="unknown keys"):
        postprocess(out, {"pin": [{"split": "test", "sourc": "x"}]})


# ---------------------------------------------------------------- Mecari round trip


def test_export_and_split_text_round_trip(tmp_path: Path, inputs: dict[str, Path]) -> None:
    out = tmp_path / "merged"
    M.merge(out, specs(inputs))
    export = tmp_path / "mac" / "input.jsonl"
    assert M.export_text(out, export) == 32
    index = read_jsonl(export)
    assert set(index[0]) >= {"utterance_id", "text_raw", "shard", "source"}

    # what `python -m hojo_jp.text.batch jsonl` writes (one id failed -> no line)
    analysed = tmp_path / "mac" / "analysed.jsonl"
    with analysed.open("w", encoding="utf-8") as fh:
        for row in index:
            if row["utterance_id"] == "gol:g2:c0":
                continue
            fh.write(
                json.dumps(
                    {
                        "utterance_id": row["utterance_id"],
                        "text_raw": row["text_raw"],
                        "reading": "よみ",
                        "analysis": {"schema": 1, "tokens": [], "text": row["text_raw"]},
                        "style": "D",
                        "text_rendered": row["text_raw"],
                        "frontend_id": "fid",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    stats = M.split_text(analysed, export, tmp_path / "mac" / "text")
    assert stats == {
        "shards": 6,
        "analysed": 31,
        "index": 32,
        "missing": 1,
        "duplicate_lines": 0,
    }
    # copy back over <data_dir>/text (what the relay does) and read as training does
    for p in (tmp_path / "mac" / "text").iterdir():
        (out / "text" / p.name).write_bytes(p.read_bytes())
    from hojo_jp.train.datasets import load_pipeline_rows

    loaded = load_pipeline_rows(out)
    assert sum(1 for r in loaded if r.get("analysis") is not None) == 31
    report = M.check(out)
    assert report["total"]["rows"] == 32 and report["total"]["analysis"] == 31
    assert report["total"]["latent"] == 32 and report["postprocessed"] is False

    with analysed.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"utterance_id": "other:1", "analysis": {}}) + "\n")
    with pytest.raises(ValueError, match="not in the index"):
        M.split_text(analysed, export, tmp_path / "mac" / "text2")


def test_export_only_kept_needs_postprocess(tmp_path: Path, inputs: dict[str, Path]) -> None:
    out = tmp_path / "merged"
    M.merge(out, [str(inputs["moe"])])
    with pytest.raises(FileNotFoundError):
        M.export_text(out, tmp_path / "x.jsonl", only_kept=True)


# ---------------------------------------------------------------- CLI


def test_cli_merge_postprocess_check(
    tmp_path: Path, inputs: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "merged"
    argv = ["merge", str(out)] + [x for s in specs(inputs) for x in ("--input", s)]
    assert M.main(argv) == 0
    assert M.main(argv) == 1  # exists, no --force
    assert "already holds" in capsys.readouterr().err
    assert (
        M.main(
            [
                "postprocess",
                str(out),
                "--ratios",
                "train=0.6,val=0.2,test=0.2",
                "--pin",
                "jsut=test",
                "--group-by",
                "moe=speaker_id",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["pinned_groups"] == 1
    assert M.main(["check", str(out)]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["postprocessed"] is True
    assert checked["by_source"]["jsut"]["split:test"] == 5


def test_parse_pin() -> None:
    assert M._parse_pin("jsut=test") == {"source": "jsut", "split": "test"}
    assert M._parse_pin("gol:game_id=g1,g2=val") == {
        "source": "gol",
        "split": "val",
        "field": "game_id",
        "values": ["g1", "g2"],
    }
    with pytest.raises(ValueError):
        M._parse_pin("gol")


def test_worker_directories_are_expanded(tmp_path: Path, inputs: dict[str, Path]) -> None:
    """p2_ingest_source.sh writes <OUT>/w0, <OUT>/w1 ...; the parent is accepted as input."""
    parent = tmp_path / "p2" / "gol-all"
    parent.mkdir()
    (inputs["gol-m0"]).rename(parent / "w0")
    (inputs["gol-m1"]).rename(parent / "w1")
    (parent / "logs").mkdir()  # not an output: ignored
    manifest = M.merge(tmp_path / "m", [f"gol={parent}"])
    assert [i["path"] for i in manifest["inputs"]] == [str(parent / "w0"), str(parent / "w1")]
    assert manifest["by_source"] == {"gol": manifest["by_source"]["gol"]}
    assert manifest["shards"] == 4
    with pytest.raises(ValueError, match="neither a pipeline output"):
        M.merge(tmp_path / "m2", [str(parent / "logs")])
