"""Deduplication of written utterances (hojo_jp.data.pipeline.dedup)."""

from __future__ import annotations

import dataclasses
import json
import random

import numpy as np
import pytest

from hojo_jp.data.pipeline.dedup import (
    DROP_AUDIO_EXACT,
    DROP_AUDIO_NEAR,
    DROP_TEXT_CAP,
    DedupConfig,
    UtteranceRecord,
    deduplicate,
    normalize_text,
    text_groups,
)

DIM = 256


def _unit(rng: np.random.Generator, dim: int = DIM) -> np.ndarray:
    v = rng.standard_normal(dim)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _near(base: np.ndarray, rng: np.random.Generator, eps: float) -> np.ndarray:
    v = base + eps * _unit(rng, base.shape[0])
    return (v / np.linalg.norm(v)).astype(np.float32)


def _rec(
    key: str,
    text: str = "こんにちは",
    *,
    speaker: str = "toy/a",
    duration: float = 1.0,
    sha: str | None = None,
    quality: float | None = None,
) -> UtteranceRecord:
    source = key.split(":", 1)[0]
    return UtteranceRecord(
        key=key,
        source=source,
        speaker_key=speaker,
        text=text,
        reading=None,
        duration=duration,
        audio_sha256=sha if sha is not None else f"sha-{key}",
        shard=0,
        quality=quality,
    )


# ---------------------------------------------------------------- normalize_text


def test_normalize_text_nfkc_and_strips_space_and_punctuation() -> None:
    assert normalize_text("Ｈｅｌｌｏ、 世界！") == "hello世界"
    assert normalize_text("「はい……」") == "はい"
    assert normalize_text("  え、 えっと？　") == "ええっと"
    assert normalize_text("♪ラララ～") == "ラララ"


def test_normalize_text_keeps_long_vowel_mark_and_digits() -> None:
    # ビール and ビル must not collapse; ｰ (half-width) becomes ー under NFKC.
    assert normalize_text("ビｰル") == "ビール"
    assert normalize_text("ビール") != normalize_text("ビル")
    assert normalize_text("１２３円") == "123円"


def test_normalize_text_empty_and_symbols_only() -> None:
    assert normalize_text("") == ""
    assert normalize_text("……！？") == ""


# ---------------------------------------------------------------- exact audio


def test_exact_audio_duplicate_keeps_key_order_without_quality() -> None:
    rng = np.random.default_rng(0)
    recs = [
        _rec("b:2", "一つ目", sha="same"),
        _rec("a:1", "別のテキスト", sha="same"),
        _rec("c:3", "三つ目", sha="other"),
    ]
    emb = np.stack([_unit(rng) for _ in recs])
    res = deduplicate(recs, emb)
    assert res.keep == {"a:1", "c:3"}
    assert res.dropped == {"b:2": (DROP_AUDIO_EXACT, "a:1")}


def test_exact_audio_duplicate_prefers_higher_quality() -> None:
    rng = np.random.default_rng(0)
    recs = [
        _rec("a:1", sha="same", quality=0.2),
        _rec("b:2", sha="same", quality=0.9),
        _rec("c:3", sha="same"),  # no quality -> lowest priority
    ]
    emb = np.stack([_unit(rng) for _ in recs])
    res = deduplicate(recs, emb)
    assert res.keep == {"b:2"}
    assert res.dropped["a:1"] == (DROP_AUDIO_EXACT, "b:2")
    assert res.dropped["c:3"] == (DROP_AUDIO_EXACT, "b:2")


def test_exact_audio_can_be_disabled() -> None:
    rng = np.random.default_rng(0)
    recs = [_rec("a:1", "あ", sha="same"), _rec("b:2", "い", sha="same")]
    emb = np.stack([_unit(rng) for _ in recs])
    res = deduplicate(recs, emb, config=DedupConfig(exact_audio=False))
    assert res.keep == {"a:1", "b:2"}


# ---------------------------------------------------------------- near audio


def test_near_duplicate_same_text_close_duration_high_cosine_is_dropped() -> None:
    rng = np.random.default_rng(1)
    base = _unit(rng)
    recs = [
        # Same clip re-encoded in another dataset: other source, other speaker_key.
        _rec("gol:1", "今日はいい天気ですね。", speaker="gol/g1/x", duration=2.00),
        _rec("moe:9", "今日は、いい天気ですね", speaker="moe/abcd", duration=2.05),
    ]
    emb = np.stack([base, _near(base, rng, 0.05)])
    res = deduplicate(recs, emb)
    assert res.keep == {"gol:1"}
    assert res.dropped == {"moe:9": (DROP_AUDIO_NEAR, "gol:1")}


def test_same_speaker_different_text_is_not_a_near_duplicate() -> None:
    # ECAPA alone cannot tell "same clip" from "same speaker, other sentence".
    rng = np.random.default_rng(2)
    base = _unit(rng)
    recs = [
        _rec("a:1", "おはよう", duration=1.0),
        _rec("a:2", "おやすみ", duration=1.0),
    ]
    emb = np.stack([base, base])
    res = deduplicate(recs, emb)
    assert res.keep == {"a:1", "a:2"}


def test_same_text_but_duration_far_apart_is_kept() -> None:
    rng = np.random.default_rng(3)
    base = _unit(rng)
    recs = [_rec("a:1", "はい", duration=0.5), _rec("a:2", "はい", duration=1.2)]
    emb = np.stack([base, base])
    res = deduplicate(recs, emb)
    assert res.keep == {"a:1", "a:2"}


def test_same_text_different_speaker_is_kept() -> None:
    rng = np.random.default_rng(4)
    recs = [
        _rec("a:1", "はい", speaker="toy/a", duration=0.5),
        _rec("a:2", "はい", speaker="toy/b", duration=0.5),
    ]
    emb = np.stack([_unit(rng), _unit(rng)])
    res = deduplicate(recs, emb)
    assert res.keep == {"a:1", "a:2"}


def test_fingerprint_disagreement_blocks_near_duplicate() -> None:
    rng = np.random.default_rng(5)
    base = _unit(rng)
    recs = [_rec("a:1", "はい", duration=0.5), _rec("a:2", "はい", duration=0.5)]
    emb = np.stack([base, base])
    fp_same = np.stack([_unit(rng, 32)] * 2)
    fp_diff = np.stack([_unit(rng, 32), _unit(rng, 32)])
    assert deduplicate(recs, emb, fp_same).keep == {"a:1"}
    assert deduplicate(recs, emb, fp_diff).keep == {"a:1", "a:2"}


def test_near_duplicate_drop_points_to_a_kept_record_not_a_chain() -> None:
    # a~b and b~c, but a !~ c: greedy keeps a, drops b, keeps c.
    rng = np.random.default_rng(6)
    recs = [
        _rec("k:a", "同じ文", duration=1.00),
        _rec("k:b", "同じ文", duration=1.10),
        _rec("k:c", "同じ文", duration=1.20),
    ]
    base = _unit(rng)
    emb = np.stack([base] * 3)
    cfg = DedupConfig(near_max_duration_diff_sec=0.12, near_max_duration_diff_ratio=0.0)
    res = deduplicate(recs, emb, config=cfg)
    assert res.keep == {"k:a", "k:c"}
    assert res.dropped == {"k:b": (DROP_AUDIO_NEAR, "k:a")}


def test_large_bucket_uses_duration_window() -> None:
    # 300 identical texts by one speaker, durations 0.5 s apart: nothing is a near duplicate.
    rng = np.random.default_rng(7)
    base = _unit(rng)
    recs = [_rec(f"s:{i:04d}", "はい", duration=0.5 + 0.5 * i) for i in range(300)]
    emb = np.stack([base] * len(recs))
    # Absolute tolerance only (3 % of a 150 s clip would exceed the 0.5 s spacing).
    cfg = DedupConfig(near_max_duration_diff_ratio=0.0)
    res = deduplicate(recs, emb, config=cfg)
    assert len(res.keep) == 300
    # Add one near copy of every 10th clip -> exactly 30 drops.
    extra = [_rec(f"t:{i:04d}", "はい", duration=0.5 + 0.5 * i + 0.01) for i in range(0, 300, 10)]
    emb2 = np.stack([base] * (len(recs) + len(extra)))
    res2 = deduplicate(recs + extra, emb2, config=cfg)
    assert len(res2.dropped) == 30
    assert all(reason == DROP_AUDIO_NEAR for reason, _ in res2.dropped.values())


# ---------------------------------------------------------------- text cap


def test_text_cap_default_keeps_all_and_reports_groups() -> None:
    rng = np.random.default_rng(8)
    recs = [
        _rec("a:1", "ありがとう", speaker="toy/a"),
        _rec("b:1", "ありがとう！", speaker="toy/b"),
        _rec("c:1", "ありがとう。", speaker="toy/c"),
        _rec("d:1", "さようなら", speaker="toy/d"),
    ]
    emb = np.stack([_unit(rng) for _ in recs])
    res = deduplicate(recs, emb)
    assert res.keep == {"a:1", "b:1", "c:1", "d:1"}
    assert res.stats["text_groups"] == 1
    assert res.stats["utterances_in_text_groups"] == 3
    assert text_groups(recs) == {"ありがとう": ["a:1", "b:1", "c:1"]}


def test_text_cap_limits_utterances_per_text() -> None:
    rng = np.random.default_rng(9)
    recs = [
        _rec("a:1", "ありがとう", speaker="toy/a", quality=0.1),
        _rec("b:1", "ありがとう！", speaker="toy/b", quality=0.8),
        _rec("c:1", "ありがとう。", speaker="toy/c", quality=0.5),
        _rec("d:1", "さようなら", speaker="toy/d"),
    ]
    emb = np.stack([_unit(rng) for _ in recs])
    res = deduplicate(recs, emb, config=DedupConfig(max_per_text=2))
    assert res.keep == {"b:1", "c:1", "d:1"}
    assert res.dropped == {"a:1": (DROP_TEXT_CAP, "b:1")}


def test_empty_normalized_text_is_never_grouped() -> None:
    rng = np.random.default_rng(10)
    base = _unit(rng)
    recs = [_rec("a:1", "……", duration=0.5), _rec("a:2", "！？", duration=0.5)]
    emb = np.stack([base, base])
    res = deduplicate(recs, emb, config=DedupConfig(max_per_text=1))
    assert res.keep == {"a:1", "a:2"}


# ---------------------------------------------------------------- determinism / io


def _mixed_dataset() -> tuple[list[UtteranceRecord], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    recs: list[UtteranceRecord] = []
    embs: list[np.ndarray] = []
    fps: list[np.ndarray] = []
    for s in range(5):
        spk = _unit(rng)
        for u in range(12):
            text = f"文{u % 4}です"
            dur = 1.0 + 0.3 * (u % 4) + 0.01 * (u // 4)
            key = f"src{s % 2}:{s}-{u}"
            sha = f"h{s}-{u % 6}"
            recs.append(_rec(key, text, speaker=f"src{s % 2}/{s}", duration=dur, sha=sha))
            embs.append(_near(spk, rng, 0.02))
            fps.append(np.full(16, float(u % 4) + 1.0, dtype=np.float32))
    return recs, np.stack(embs), np.stack(fps)


def test_result_is_independent_of_input_order() -> None:
    recs, emb, fp = _mixed_dataset()
    res = deduplicate(recs, emb, fp, DedupConfig(max_per_text=3))
    assert res.dropped  # the fixture really contains duplicates
    perm = list(range(len(recs)))
    random.Random(0).shuffle(perm)
    res2 = deduplicate([recs[i] for i in perm], emb[perm], fp[perm], DedupConfig(max_per_text=3))
    assert res2.keep == res.keep
    assert res2.dropped == res.dropped
    assert res2.stats == res.stats


def test_to_json_is_serializable() -> None:
    recs, emb, fp = _mixed_dataset()
    res = deduplicate(recs, emb, fp)
    payload = json.loads(json.dumps(res.to_json()))
    assert sorted(payload["keep"]) == payload["keep"]
    assert set(payload["keep"]) == res.keep
    some = next(iter(res.dropped))
    assert payload["dropped"][some]["reason"] == res.dropped[some][0]
    assert payload["stats"]["input"] == len(recs)


def test_empty_input() -> None:
    res = deduplicate([], np.zeros((0, DIM), dtype=np.float32))
    assert res.keep == set()
    assert res.dropped == {}


def test_shape_and_key_validation() -> None:
    rng = np.random.default_rng(12)
    recs = [_rec("a:1"), _rec("a:2", "x")]
    with pytest.raises(ValueError):
        deduplicate(recs, np.stack([_unit(rng)]))
    with pytest.raises(ValueError):
        deduplicate(recs, np.stack([_unit(rng)] * 2), np.zeros((3, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        deduplicate([_rec("a:1"), _rec("a:1", "x")], np.stack([_unit(rng)] * 2))
    with pytest.raises(ValueError):
        DedupConfig(max_per_text=0)


# ---------------------------------------------------------------- cross-transcript matching


def test_near_text_fields_match_asr_text_and_reading_across_sources() -> None:
    from hojo_jp.data.pipeline.dedup import match_keys, normalize_reading

    rng = np.random.default_rng(5)
    voice = _unit(rng)
    script = dataclasses.replace(
        _rec("gol:1", "今日は、世界！", speaker="gol/a", duration=2.0), asr_text="こんにちは世界"
    )
    transcript = dataclasses.replace(
        _rec("moe:1", "こんにちは世界", speaker="moe/x", duration=2.02, quality=1.0)
    )
    by_reading = dataclasses.replace(
        _rec("cv:1", "全然違う表記", speaker="cv/y", duration=2.01), reading="コンニチハセカイ"
    )
    other = dataclasses.replace(
        _rec("jvs:1", "別の文", speaker="jvs/z", duration=2.0), reading="こんにちはせかい"
    )
    emb = np.stack(
        [voice, _near(voice, rng, 0.01), _near(voice, rng, 0.01), _near(voice, rng, 0.01)]
    )
    records = [script, transcript, by_reading, other]

    plain = deduplicate(records, emb)  # default: original text only
    assert plain.dropped == {}

    result = deduplicate(records, emb, config=DedupConfig(near_text_fields=["text", "asr_text"]))
    assert result.dropped == {"gol:1": (DROP_AUDIO_NEAR, "moe:1")}  # moe has the quality
    assert result.stats["cross_source"] == 1

    full = deduplicate(
        records, emb, config=DedupConfig(near_text_fields=("text", "asr_text", "reading"))
    )
    assert set(full.dropped) == {"gol:1", "jvs:1"}  # readings match in either kana script
    assert full.dropped["jvs:1"] == (DROP_AUDIO_NEAR, "cv:1")
    assert normalize_reading("コンニチハ、セカイ") == "こんにちはせかい"
    assert match_keys(script, ("text", "asr_text")) == {"t\x00今日は世界", "t\x00こんにちは世界"}
    with pytest.raises(ValueError):
        DedupConfig(near_text_fields=("speaker",))
    with pytest.raises(ValueError):
        DedupConfig(near_text_fields=())
