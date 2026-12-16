"""Speaker clustering, train/val/test split and leakage checks (hojo_jp.data.pipeline.split)."""

from __future__ import annotations

import dataclasses
import json
import math
import random
from collections import defaultdict

import numpy as np
import pytest

from hojo_jp.data.pipeline.dedup import UtteranceRecord, normalize_text
from hojo_jp.data.pipeline.split import (
    EXCLUDE_TEXT_LEAK,
    SpeakerClusters,
    assign_splits,
    build_speaker_profiles,
    check_leakage,
    cluster_speakers,
)

DIM = 256


def _unit(rng: np.random.Generator, dim: int = DIM) -> np.ndarray:
    v = rng.standard_normal(dim)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _near(base: np.ndarray, rng: np.random.Generator, eps: float) -> np.ndarray:
    v = base + eps * _unit(rng, base.shape[0])
    return (v / np.linalg.norm(v)).astype(np.float32)


def _rec(
    key: str, speaker: str, text: str, duration: float = 2.0, source: str | None = None
) -> UtteranceRecord:
    return UtteranceRecord(
        key=key,
        source=source or speaker.split("/", 1)[0],
        speaker_key=speaker,
        text=text,
        reading=None,
        duration=duration,
        audio_sha256=f"sha-{key}",
        shard=0,
    )


def _actors_dataset(
    n_actors: int = 3,
    utts_per_char: int = 8,
    seed: int = 0,
    shared_texts: bool = False,
) -> tuple[list[UtteranceRecord], np.ndarray, dict[str, int]]:
    """``n_actors`` voice actors, each voicing two characters (= two speaker_keys).

    The two characters of one actor live in different sources (gol / moe), so clustering
    must bundle them across sources. Returns ``(records, embeddings, actor_of_speaker)``.
    """
    rng = np.random.default_rng(seed)
    recs: list[UtteranceRecord] = []
    embs: list[np.ndarray] = []
    actor_of: dict[str, int] = {}
    for a in range(n_actors):
        actor = _unit(rng)
        for c, source in enumerate(("gol", "moe")):
            char = _near(actor, rng, 0.2)  # cos(char1, char2) ~ 0.96
            spk = f"{source}/actor{a:02d}/char{c}"
            actor_of[spk] = a
            for u in range(utts_per_char):
                text = f"共通の台詞{u}" if shared_texts and u < 2 else f"{spk}の台詞{u}"
                recs.append(_rec(f"{source}:{a}-{c}-{u}", spk, text, duration=1.0 + 0.25 * u))
                embs.append(_near(char, rng, 0.3))  # cos(utt, char) ~ 0.96
    return recs, np.stack(embs), actor_of


# ---------------------------------------------------------------- profiles


def test_build_profiles_centroid_close_to_character_and_robust_to_outlier() -> None:
    rng = np.random.default_rng(0)
    char = _unit(rng)
    recs = [_rec(f"x:{i}", "x/spk", f"t{i}") for i in range(10)]
    embs = [_near(char, rng, 0.3) for _ in range(9)] + [_unit(rng)]  # one mislabelled clip
    profiles = build_speaker_profiles(recs, np.stack(embs))
    prof = profiles["x/spk"]
    assert prof.n_utterances == 10
    assert float(prof.centroid @ char) > 0.99
    assert prof.dispersion > 0.0
    assert abs(float(np.linalg.norm(prof.centroid)) - 1.0) < 1e-5


def test_build_profiles_sampling_cap_and_invalid_embeddings() -> None:
    rng = np.random.default_rng(1)
    char = _unit(rng)
    recs = [_rec(f"x:{i}", "x/spk", f"t{i}") for i in range(20)]
    recs.append(_rec("y:0", "y/zero", "t"))
    embs = [_near(char, rng, 0.3) for _ in range(20)] + [np.zeros(DIM, dtype=np.float32)]
    profiles = build_speaker_profiles(recs, np.stack(embs), max_samples_per_speaker=5)
    assert profiles["x/spk"].n_samples == 5
    assert "y/zero" not in profiles  # no usable embedding -> no profile


# ---------------------------------------------------------------- clustering


def test_two_characters_of_one_actor_are_bundled_across_sources() -> None:
    recs, emb, actor_of = _actors_dataset(n_actors=3)
    clusters = cluster_speakers(build_speaker_profiles(recs, emb))
    assert isinstance(clusters, SpeakerClusters)
    for mapping in (clusters.voice_cluster, clusters.split_group):
        by_actor: dict[int, set[str]] = defaultdict(set)
        for spk, cid in mapping.items():
            by_actor[actor_of[spk]].add(cid)
        assert all(len(ids) == 1 for ids in by_actor.values())
        assert len({next(iter(ids)) for ids in by_actor.values()}) == 3
    assert clusters.split_group["gol/actor00/char0"].startswith("sg:")
    assert clusters.voice_cluster["gol/actor00/char0"] == "vc:gol/actor00/char0"
    summary = clusters.summary()
    assert summary["speakers"] == 6
    assert summary["voice_clusters"] == 3
    assert summary["split_groups"] == 3
    json.dumps(clusters.to_json())


def _chain_profiles() -> dict[str, np.ndarray]:
    # Unit vectors on a circle: cos(A,B)=cos(B,C)=0.95, cos(A,C)=0.805.
    step = math.acos(0.95)
    vecs = {}
    for name, k in (("s/A", 0), ("s/B", 1), ("s/C", 2)):
        v = np.zeros(DIM, dtype=np.float32)
        v[0], v[1] = math.cos(k * step), math.sin(k * step)
        vecs[name] = v
    return vecs


def test_complete_linkage_is_fine_and_single_linkage_is_coarse_and_nested() -> None:
    vecs = _chain_profiles()
    recs = [_rec(f"k:{n}", n, "t") for n in vecs]
    profiles = build_speaker_profiles(recs, np.stack(list(vecs.values())))
    clusters = cluster_speakers(profiles, voice_threshold=0.92, split_threshold=0.92)
    # Single linkage chains A-B-C into one split group.
    assert len(set(clusters.split_group.values())) == 1
    # Complete linkage never puts A and C (cos 0.805) together.
    assert clusters.voice_cluster["s/A"] != clusters.voice_cluster["s/C"]
    assert len(set(clusters.voice_cluster.values())) == 2
    # Every voice cluster lies inside one split group.
    vc_to_sg: dict[str, set[str]] = defaultdict(set)
    for spk, vc in clusters.voice_cluster.items():
        vc_to_sg[vc].add(clusters.split_group[spk])
    assert all(len(v) == 1 for v in vc_to_sg.values())


def test_block_size_does_not_change_clustering() -> None:
    recs, emb, _ = _actors_dataset(n_actors=6, seed=3)
    profiles = build_speaker_profiles(recs, emb)
    big = cluster_speakers(profiles, block_rows=4096)
    tiny = cluster_speakers(profiles, block_rows=2)
    assert big.voice_cluster == tiny.voice_cluster
    assert big.split_group == tiny.split_group


def test_cluster_threshold_validation_and_component_cap() -> None:
    vecs = _chain_profiles()
    recs = [_rec(f"k:{n}", n, "t") for n in vecs]
    profiles = build_speaker_profiles(recs, np.stack(list(vecs.values())))
    with pytest.raises(ValueError):
        cluster_speakers(profiles, voice_threshold=float("nan"))
    with pytest.raises(ValueError):
        cluster_speakers(profiles, max_component_size=2)
    assert cluster_speakers({}).voice_cluster == {}


# ---------------------------------------------------------------- splitting


def _many_actor_dataset(
    seed: int = 0, shared_texts: bool = False
) -> tuple[list[UtteranceRecord], np.ndarray, dict[str, int], SpeakerClusters]:
    recs, emb, actor_of = _actors_dataset(
        n_actors=40, utts_per_char=6, seed=seed, shared_texts=shared_texts
    )
    clusters = cluster_speakers(build_speaker_profiles(recs, emb))
    return recs, emb, actor_of, clusters


RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def test_split_keeps_each_actor_in_one_split_and_meets_duration_ratios() -> None:
    recs, emb, actor_of, clusters = _many_actor_dataset()
    res = assign_splits(recs, clusters, RATIOS, seed=0)
    assert set(res.split_of) == {r.key for r in recs}  # nothing excluded without shared text
    by_actor: dict[int, set[str]] = defaultdict(set)
    for r in recs:
        by_actor[actor_of[r.speaker_key]].add(res.split_of[r.key])
    assert all(len(s) == 1 for s in by_actor.values())
    total = sum(r.duration for r in recs)
    group_dur = total / 40
    for name, ratio in RATIOS.items():
        got = res.stats["splits"][name]["duration"]
        assert abs(got - ratio * total) <= group_dur + 1e-6, (name, got)
    report = check_leakage(recs, res, clusters, speaker_embeddings=emb)
    assert report.ok
    assert report.group_leaks == {}
    assert report.speaker_leaks == {}
    assert report.text_leaks_count == 0
    # Different actors are far apart, so the closest cross-split pair is well below 0.92.
    assert report.cross_split["max_cos"] < 0.5
    json.dumps(report.to_json())
    json.dumps(res.to_json())


def test_split_is_deterministic_and_independent_of_input_order() -> None:
    recs, emb, _, clusters = _many_actor_dataset(shared_texts=True)
    a = assign_splits(recs, clusters, RATIOS, seed=7)
    b = assign_splits(recs, clusters, RATIOS, seed=7)
    perm = list(range(len(recs)))
    random.Random(1).shuffle(perm)
    shuffled = [recs[i] for i in perm]
    clusters2 = cluster_speakers(build_speaker_profiles(shuffled, emb[perm]))
    assert clusters2.split_group == clusters.split_group
    c = assign_splits(shuffled, clusters2, RATIOS, seed=7)
    assert a.split_of == b.split_of == c.split_of
    assert a.excluded == c.excluded
    d = assign_splits(recs, clusters, RATIOS, seed=8)
    assert d.group_split != a.group_split


@pytest.mark.parametrize("policy", ["drop_train", "drop_eval"])
def test_text_leak_policies(policy: str) -> None:
    recs, emb, _, clusters = _many_actor_dataset(shared_texts=True)
    res = assign_splits(recs, clusters, RATIOS, seed=0, text_leak_policy=policy)
    assert res.excluded  # the shared lines really crossed splits
    assert set(res.excluded.values()) == {EXCLUDE_TEXT_LEAK}
    assert set(res.split_of).isdisjoint(res.excluded)
    assert set(res.split_of) | set(res.excluded) == {r.key for r in recs}
    texts: dict[str, set[str]] = defaultdict(set)
    for r in recs:
        if r.key in res.split_of:
            texts[normalize_text(r.text)].add(res.split_of[r.key])
    assert all(len(s) == 1 for s in texts.values())
    # Which side lost the utterances depends on the policy.
    lost = {
        res.group_split[clusters.split_group[r.speaker_key]] for r in recs if r.key in res.excluded
    }
    if policy == "drop_train":
        # train always loses; between val and test, test has priority.
        assert "train" in lost
        assert "test" not in lost
    else:
        assert "train" not in lost
    assert check_leakage(recs, res, clusters, speaker_embeddings=emb).ok


def test_tiny_dataset_does_not_break() -> None:
    # 3 actors only: no group fits the 10 % targets, eval splits are filled by force.
    recs, emb, actor_of = _actors_dataset(n_actors=3, utts_per_char=4)
    clusters = cluster_speakers(build_speaker_profiles(recs, emb))
    res = assign_splits(recs, clusters, RATIOS, seed=0)
    assert {s for s in res.split_of.values()} == {"train", "val", "test"}
    assert res.warnings
    assert check_leakage(recs, res, clusters, speaker_embeddings=emb).ok
    # Opting out leaves val/test empty with a warning instead of forcing them.
    res2 = assign_splits(recs, clusters, RATIOS, seed=0, ensure_nonempty=False)
    assert set(res2.split_of.values()) == {"train"}
    assert any("val" in w for w in res2.warnings)


def test_single_group_goes_to_train() -> None:
    recs = [_rec(f"a:{i}", "a/spk", f"文{i}") for i in range(5)]
    res = assign_splits(recs, {"a/spk": "sg:a/spk"}, RATIOS, seed=0)
    assert set(res.split_of.values()) == {"train"}
    assert res.stats["splits"]["val"]["utterances"] == 0
    assert res.warnings


def test_empty_records_and_ratio_validation() -> None:
    res = assign_splits([], {}, RATIOS, seed=0)
    assert res.split_of == {}
    with pytest.raises(ValueError):
        assign_splits([], {}, {"train": 0.5, "val": -0.1}, seed=0)
    with pytest.raises(ValueError):
        assign_splits([], {}, {"val": 0.5, "test": 0.5}, seed=0)  # no train split
    with pytest.raises(ValueError):
        assign_splits([], {}, RATIOS, seed=0, text_leak_policy="nope")


def test_speakers_missing_from_groups_get_their_own_group() -> None:
    recs = [_rec(f"a:{i}", f"a/spk{i % 4}", f"文{i}") for i in range(40)]
    res = assign_splits(recs, {}, RATIOS, seed=0)
    by_spk: dict[str, set[str]] = defaultdict(set)
    for r in recs:
        by_spk[r.speaker_key].add(res.split_of[r.key])
    assert all(len(s) == 1 for s in by_spk.values())
    assert res.stats["ungrouped_speakers"] == 4


# ---------------------------------------------------------------- leakage check


def test_check_leakage_detects_planted_leaks() -> None:
    recs, emb, _, clusters = _many_actor_dataset()
    res = assign_splits(recs, clusters, RATIOS, seed=0)
    splits = dict(res.split_of)
    # Move one character of a train actor to test: speaker group leak + high cross-split cos.
    victim = next(r for r in recs if splits[r.key] == "train")
    for r in recs:
        if r.speaker_key == victim.speaker_key:
            splits[r.key] = "test"
    # Plant a text leak between two different eval/train speakers.
    other = next(r for r in recs if splits[r.key] == "val")
    recs2 = [
        dataclasses.replace(r, text="漏れた台詞") if r.key in (victim.key, other.key) else r
        for r in recs
    ]
    report = check_leakage(recs2, splits, clusters, speaker_embeddings=emb, top_k=5)
    assert not report.ok
    assert clusters.split_group[victim.speaker_key] in report.group_leaks
    assert report.text_leaks_count == 1
    assert "漏れた台詞" in report.text_leaks
    assert report.cross_split["max_cos"] > 0.92
    assert report.cross_split["pairs_at_threshold"] >= 1
    top = report.cross_split["top_pairs"]
    assert len(top) == 5
    assert top[0]["cos"] >= top[-1]["cos"]


def test_check_leakage_detects_audio_hash_across_splits() -> None:
    recs = [_rec("a:1", "a/x", "一"), _rec("b:1", "b/y", "二")]
    recs[1] = dataclasses.replace(recs[1], audio_sha256=recs[0].audio_sha256)
    report = check_leakage(recs, {"a:1": "train", "b:1": "test"}, {})
    assert report.audio_leaks_count == 1
    assert not report.ok


# ---------------------------------------------------------------- split units and pins


def test_merge_split_groups_unions_units_and_keeps_ids_order_free() -> None:
    from hojo_jp.data.pipeline.split import merge_split_groups

    groups = {"gol/g1/a": "sg:gol/g1/a", "gol/g1/b": "sg:gol/g1/b", "gol/g2/c": "sg:gol/g1/a"}
    merged = merge_split_groups(groups, [["gol/g1/b", "gol/g1/a"], ["moe/x"]])
    assert merged == {
        "gol/g1/a": "sg:gol/g1/a",
        "gol/g1/b": "sg:gol/g1/a",
        "gol/g2/c": "sg:gol/g1/a",  # linked to a by voice, so it follows
        "moe/x": "sg:moe/x",
    }
    assert merge_split_groups(groups, iter([["gol/g1/a", "gol/g1/b"]])) == {
        k: v for k, v in merged.items() if k != "moe/x"
    }


def test_pinned_groups_are_fixed_and_count_toward_targets() -> None:
    records = [
        _rec(f"s{i}:{j}", f"s{i}/spk", f"text {i} {j}", duration=10.0)
        for i in range(20)
        for j in range(5)
    ]
    groups = {f"s{i}/spk": f"sg:s{i}/spk" for i in range(20)}
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    pinned = {"sg:s3/spk": "test", "sg:s4/spk": "train"}
    result = assign_splits(records, groups, ratios, seed=0, pinned=pinned)
    assert result.group_split["sg:s3/spk"] == "test"
    assert result.group_split["sg:s4/spk"] == "train"
    # the pinned group fills 50 s of the 100 s test target; hashing adds one more group
    assert sum(1 for g, s in result.group_split.items() if s == "test") == 2
    assert result.stats["pinned_groups"] == {"test": 1, "train": 1}
    with pytest.raises(ValueError, match="unknown split"):
        assign_splits(records, groups, ratios, pinned={"sg:s3/spk": "dev"})
