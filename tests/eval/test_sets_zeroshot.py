"""Zero-shot (unseen-speaker) eval set from the merged dataset: selection, ids, audio, build.

No real data, Mecari or VAE: ``_render`` is replaced by a fake renderer, the decoder by a
sine generator, and a tiny merged directory is written under ``tmp_path``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.data.pipeline.writer import CACHE_FORMAT_VERSION, _StoreDir
from hojo_jp.eval.manifest import load_eval_set
from hojo_jp.eval.sets import zeroshot
from hojo_jp.eval.sets.zeroshot import (
    ZeroShotPair,
    build,
    build_eval_set,
    cluster_embeddings,
    materialize_audio,
    select_pairs,
)

SR = 8000
HOP = int(SR / 12.5)  # samples per 12.5 Hz latent frame


@pytest.fixture(autouse=True)
def fake_render(monkeypatch: pytest.MonkeyPatch) -> None:
    def render(analysis: dict[str, Any], style: str) -> tuple[str, str]:
        return f"<{style}>{analysis['text']}", f"fake-{style}-r1"

    monkeypatch.setattr(zeroshot, "_render", render)


def make_row(
    uid: str,
    speaker: str,
    duration: float,
    text: str,
    *,
    source: str = "gol",
    split: str = "test",
    excluded: bool = False,
    game_id: str | None = None,
    analysis: bool = True,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "utterance_id": uid,
        "speaker_id": speaker,
        "duration": duration,
        "source": source,
        "text_raw": text,
        "split": split,
        "excluded": excluded,
        "voice_cluster_id": None,
    }
    if game_id is not None:
        row["game_id"] = game_id
    if analysis:
        row["analysis"] = {"text": text, "normalized_text": text, "tokens": []}
    return row


def speakers_rows(n_spk: int = 5, n_utt: int = 6, source: str = "gol") -> list[dict[str, Any]]:
    rows = []
    for s in range(n_spk):
        for u in range(n_utt):
            rows.append(
                make_row(
                    f"{source}-s{s}-u{u}",
                    f"{source}/g{s % 2}/spk{s}",
                    3.0 + u,
                    f"話者{s}の文{u}です。",
                    source=source,
                    game_id=f"game{s % 2}abcdef0123",
                )
            )
    return rows


def sine(n: int, freq: float = 220.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / SR
    return (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class FakeDecoder:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, lat: np.ndarray) -> tuple[np.ndarray, int]:
        self.calls += 1
        assert lat.ndim == 2 and lat.shape[1] == 64
        return sine(lat.shape[0] * HOP), SR


def fake_latent(duration: float) -> np.ndarray:
    return np.full((max(1, round(duration * 12.5)), 64), 0.01, dtype=np.float32)


# --------------------------------------------------------------------------- selection


def test_per_speaker_and_total_caps() -> None:
    rows = speakers_rows()
    pairs = select_pairs(rows, source="gol", max_per_speaker=2)
    assert len(pairs) == 10
    assert all(n == 2 for n in _count(p.speaker for p in pairs).values())

    pairs = select_pairs(rows, source="gol", max_per_speaker=4, max_items=3)
    assert len(pairs) == 3
    assert len({p.speaker for p in pairs}) == 3  # round-robin spreads over speakers


def test_reference_rules() -> None:
    rows = speakers_rows()
    # A short clip that may not be a reference (< min_ref_s) but is a valid target.
    rows.append(make_row("gol-s0-short", "gol/g0/spk0", 1.5, "短い文。", game_id="game0x"))
    pairs = select_pairs(rows, source="gol", max_per_speaker=10, max_ref_s=6.0)
    by_spk: dict[str, set[str]] = {}
    durations = {r["utterance_id"]: r["duration"] for r in rows}
    for p in pairs:
        assert p.target_uid != p.reference_uid
        assert p.text != p.reference_text
        assert 2.0 <= durations[p.reference_uid] <= 6.0
        assert p.synth_text == f"<D>{p.text}" and p.frontend_id == "fake-D-r1"
        by_spk.setdefault(p.speaker, set()).add(p.reference_uid)
    assert all(len(refs) == 1 for refs in by_spk.values())  # one reference per speaker
    assert "gol-s0-short" in {p.target_uid for p in pairs}
    assert "gol-s0-short" not in {p.reference_uid for p in pairs}


def test_deterministic_and_input_order_independent() -> None:
    rows = speakers_rows()
    a = select_pairs(rows, source="gol", seed=3)
    shuffled = list(rows)
    random.Random(1).shuffle(shuffled)
    assert select_pairs(shuffled, source="gol", seed=3) == a
    assert select_pairs(rows, source="gol", seed=4) != a


def test_same_sentence_dropped() -> None:
    rows = [
        make_row("a1", "A", 3.0, "同じ文です。"),
        make_row("a2", "A", 3.0, "同じ文です"),  # same after normalization
        make_row("b1", "B", 3.0, "Bの参照。"),
        make_row("b2", "B", 3.0, "同じ文です。"),
        make_row("c1", "C", 3.0, "Cの参照。"),
        make_row("c2", "C", 3.0, "同じ文です。"),
    ]
    pairs = select_pairs(rows, source="gol", min_ref_s=2.0)
    texts = [p.text for p in pairs]
    assert len(set(texts)) == len(texts)
    for p in pairs:
        assert zeroshot._text_key({"text_raw": p.text}) != zeroshot._text_key(
            {"text_raw": p.reference_text}
        )
    # "同じ文です" is used at most once across speakers.
    assert sum(t.startswith("同じ文です") for t in texts) <= 1


def test_filters() -> None:
    rows = [
        make_row("ok1", "S", 3.0, "参照です。"),
        make_row("ok2", "S", 3.0, "目的です。"),
        make_row("train", "S", 3.0, "学習の文。", split="train"),
        make_row("excl", "S", 3.0, "除外の文。", excluded=True),
        make_row("other", "S", 3.0, "別ソースの文。", source="jvnv"),
        make_row("noana", "S", 3.0, "解析なしの文。", analysis=False),
        make_row("long", "S", 20.0, "長すぎる文。"),
    ]
    pairs = select_pairs(rows, source="gol", max_per_speaker=10)
    used = {p.target_uid for p in pairs} | {p.reference_uid for p in pairs}
    assert used == {"ok1", "ok2"}
    assert select_pairs(rows, source="gol", split="train") == []


def test_game_id_prefix() -> None:
    rows = speakers_rows()
    pairs = select_pairs(rows, source="gol", game_ids=["game1abc"], max_per_speaker=10)
    assert pairs and all(p.game_id is not None for p in pairs)
    assert {p.game_id for p in pairs} == {"game1abcdef0123"}
    assert select_pairs(rows, source="gol", game_ids="game1abcdef0123") != []
    assert select_pairs(rows, source="gol", game_ids=["nope"]) == []


def _two_group_embeddings(rng: np.random.Generator, uids: list[str]) -> dict[str, np.ndarray]:
    base = rng.normal(size=(2, 256))
    out = {}
    for i, uid in enumerate(uids):
        out[uid] = (base[i % 2] + 0.05 * rng.normal(size=256)).reshape(1, 256)
    return out


def test_embedding_mode_clusters_two_speakers() -> None:
    rng = np.random.default_rng(0)
    # FLEURS style: speaker_id is the sentence id, two readers per sentence.
    rows = []
    for k in range(8):
        rows.append(
            make_row(f"f{k}", f"fleurs_ja/{k // 2}", 3.0 + k % 3, f"文{k}。", source="fleurs_ja")
        )
    uids = [r["utterance_id"] for r in rows]
    emb = _two_group_embeddings(rng, uids)
    # An outlier that forms its own cluster and must be dropped.
    rows.append(make_row("solo", "fleurs_ja/x", 4.0, "独り。", source="fleurs_ja"))
    emb["solo"] = rng.normal(size=(1, 256))

    pairs = select_pairs(
        rows, source="fleurs_ja", speaker_mode="embedding", embeddings=emb, max_per_speaker=10
    )
    speakers = {p.speaker for p in pairs}
    assert len(speakers) == 2
    assert all(s.startswith("fleurs_ja/pseudo-") for s in speakers)
    group = {uid: int(uid[1:]) % 2 for uid in uids}
    for p in pairs:
        assert group[p.target_uid] == group[p.reference_uid]
    assert "solo" not in {p.target_uid for p in pairs} | {p.reference_uid for p in pairs}

    with pytest.raises(ValueError, match="embeddings"):
        select_pairs(rows, source="fleurs_ja", speaker_mode="embedding")


def test_cluster_is_complete_linkage() -> None:
    # 0, 25, 50 degrees: neighbours 0.906, ends 0.643. Single linkage would chain all three.
    def vec(deg: float) -> np.ndarray:
        r = np.deg2rad(deg)
        return np.array([np.cos(r), np.sin(r)])

    labels = cluster_embeddings({"a": vec(0), "b": vec(25), "c": vec(50)}, 0.75)
    assert len(set(labels.values())) == 2
    assert cluster_embeddings({"a": vec(0), "b": vec(25), "c": vec(50)}, 0.6) == {
        "a": 0,
        "b": 0,
        "c": 0,
    }
    assert cluster_embeddings({}, 0.75) == {}


# --------------------------------------------------------------------------- eval set + audio


def _pairs() -> list[ZeroShotPair]:
    return select_pairs(speakers_rows(n_spk=3, n_utt=4), source="gol", max_per_speaker=2)


def test_build_eval_set_ids_and_paths() -> None:
    pairs = _pairs()
    es = build_eval_set(pairs, name="zeroshot_gol", meta={"selection": {"seed": 0}})
    assert [it.id for it in es.items] == [f"gol-{n:04d}" for n in range(len(pairs))]
    for it, p in zip(es.items, pairs, strict=True):
        assert "/" not in it.id
        assert it.reference_audio == f"audio/ref/{it.id}.wav"
        assert it.target_audio == f"audio/target/{it.id}.wav"
        assert it.text == p.text and it.synth_text == p.synth_text
        assert it.category == "normal" and it.subset == "gol" and it.speaker == p.speaker
        assert it.meta["utterance_id"] == p.target_uid
        assert it.meta["reference_uid"] == p.reference_uid
        assert it.meta["frontend_id"] == "fake-D-r1"
        assert it.meta["game_id"] == p.game_id
    assert es.meta["frontend_ids"] == ["fake-D-r1"]
    assert es.meta["selection"] == {"seed": 0}


def test_materialize_audio_and_resume(tmp_path: Path) -> None:
    pairs = _pairs()
    es = build_eval_set(pairs, name="zeroshot_gol")
    durations = {r["utterance_id"]: r["duration"] for r in speakers_rows(n_spk=3, n_utt=4)}
    dec = FakeDecoder()
    stats = materialize_audio(
        es, latents=lambda uid: fake_latent(durations[uid]), decode=dec, out_dir=tmp_path
    )
    n = len(es.items)
    n_refs = len({p.reference_uid for p in pairs})
    assert stats["written_target"] == n and stats["written_ref"] == n
    assert dec.calls == n + n_refs  # each reference decoded once
    for it in es.items:
        info = sf.info(str(tmp_path / str(it.target_audio)))
        assert info.samplerate == SR
        assert abs(info.duration - durations[it.meta["utterance_id"]]) < 0.1
        assert (tmp_path / str(it.reference_audio)).is_file()
    assert not list(tmp_path.rglob("*.partial.wav"))

    (tmp_path / str(es.items[0].target_audio)).unlink()
    dec2 = FakeDecoder()
    stats = materialize_audio(
        es, latents=lambda uid: fake_latent(durations[uid]), decode=dec2, out_dir=tmp_path
    )
    assert stats["written_target"] == 1 and stats["skipped_target"] == n - 1
    assert stats["skipped_ref"] == n and dec2.calls == 1


# --------------------------------------------------------------------------- build (end to end)


def _store(root: Path, kind: str, dim: int, rows: list[tuple[str, np.ndarray]]) -> None:
    meta = {
        "dtype": "float16",
        "cache_format": CACHE_FORMAT_VERSION,
        "record_kind": kind,
        "row_dim": dim,
    }
    store = _StoreDir(root, meta)
    data, index = store.encode(rows)
    bin_path, idx_path = store.paths(0)
    bin_path.write_bytes(data)
    idx_path.write_bytes(index)


def _write_merged(root: Path, rows: list[dict[str, Any]], emb: dict[str, np.ndarray]) -> None:
    for sub in ("manifest", "text", "splits"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    manifest_keys = ("utterance_id", "speaker_id", "duration", "source", "game_id", "text_raw")
    with (
        (root / "manifest" / "shard-00000.jsonl").open("w", encoding="utf-8") as fm,
        (root / "text" / "shard-00000.jsonl").open("w", encoding="utf-8") as ft,
        (root / "splits" / "assignments.jsonl").open("w", encoding="utf-8") as fs,
    ):
        for r in rows:
            m = {k: r[k] for k in manifest_keys if k in r}
            m["text_normalized"] = r["text_raw"]
            fm.write(json.dumps(m, ensure_ascii=False) + "\n")
            t = {"utterance_id": r["utterance_id"], "analysis": r.get("analysis")}
            ft.write(json.dumps(t, ensure_ascii=False) + "\n")
            a = {
                "utterance_id": r["utterance_id"],
                "split": r["split"],
                "excluded": r["excluded"],
                "voice_cluster_id": "vc",
            }
            fs.write(json.dumps(a) + "\n")
    _store(
        root / "latents",
        "acoustic_latent",
        64,
        [(r["utterance_id"], fake_latent(r["duration"])) for r in rows],
    )
    _store(root / "speaker", "speaker_embedding", 256, sorted(emb.items()))


def test_build_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    rows = [
        make_row(f"f{k}", f"fleurs_ja/{k // 2}", 3.0 + k % 3, f"文{k}。", source="fleurs_ja")
        for k in range(8)
    ]
    rows.append(make_row("dev", "fleurs_ja/9", 3.0, "開発の文。", source="fleurs_ja", split="dev"))
    emb = _two_group_embeddings(rng, [r["utterance_id"] for r in rows])
    data = tmp_path / "merged"
    _write_merged(data, rows, emb)

    made: list[FakeDecoder] = []

    def fake_vae(package_dir: str, device: str = "cuda") -> FakeDecoder:
        assert package_dir == "PKG" and device == "cpu"
        made.append(FakeDecoder())
        return made[-1]

    monkeypatch.setattr(zeroshot, "vae_decoder", fake_vae)
    out = tmp_path / "out"
    path = build(data, out, source="fleurs_ja", vae_package="PKG", device="cpu", max_items=4)
    assert path == out / "eval_set.json"
    es = load_eval_set(path)
    assert len(es.items) == 4
    assert es.meta["selection"]["speaker_mode"] == "embedding"
    assert {it.speaker for it in es.items} <= {"fleurs_ja/pseudo-000", "fleurs_ja/pseudo-001"}
    assert all("dev" != it.meta["utterance_id"] for it in es.items)
    for it in es.items:
        assert (out / str(it.target_audio)).is_file() and (out / str(it.reference_audio)).is_file()
    info = json.loads((out / "build_info.json").read_text())
    assert info["n_items"] == 4 and info["n_speakers"] == 2
    assert info["clusters"]["n_clusters_ge2"] == 2
    assert info["frontend_ids"] == ["fake-D-r1"]
    assert info["audio"]["written_target"] == 4
    assert len((out / "pairs.jsonl").read_text().splitlines()) == 4

    # Complete: nothing is rebuilt and no decoder is made.
    assert build(data, out, source="fleurs_ja", vae_package="PKG", device="cpu", max_items=4)
    assert len(made) == 1
    # Missing audio only: decoded again with the stored eval set.
    (out / str(es.items[0].target_audio)).unlink()
    build(data, out, source="fleurs_ja", vae_package="PKG", device="cpu", max_items=4)
    assert len(made) == 2 and made[-1].calls == 1
    # A different selection needs force.
    with pytest.raises(ValueError, match="different selection"):
        build(data, out, source="fleurs_ja", vae_package="PKG", device="cpu", max_items=2)
    build(data, out, source="fleurs_ja", vae_package="PKG", device="cpu", max_items=2, force=True)
    assert len(load_eval_set(path).items) == 2
    assert len(list((out / "audio" / "target").glob("*.wav"))) == 2  # stale audio removed

    # CLI on the same output (already complete).
    assert (
        zeroshot.main(
            [
                "--data-dir",
                str(data),
                "--source",
                "fleurs_ja",
                "--out-dir",
                str(out),
                "--vae-package",
                "PKG",
                "--device",
                "cpu",
                "--max-items",
                "2",
            ]
        )
        == 0
    )
    assert len(made) == 3  # first build + resume + force; the CLI run reused everything


def _count(values: Any) -> dict[Any, int]:
    out: dict[Any, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out
