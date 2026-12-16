"""JVS unseen-speaker reference set: parsing, deterministic selection, manifest fields.

Every test builds a tiny fake JVS tree under ``tmp_path`` (numpy + soundfile); no real
JVS audio is needed or stored in the repository.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.eval.manifest import load_reference_set, save_reference_set
from hojo_jp.eval.sets.jvs import (
    DEFAULT_SEED,
    JVS_SOURCE,
    REFERENCE_SET_NAME,
    build_jvs_reference_set,
    duration_bucket,
    find_jvs_root,
    read_gender_f0range,
    read_transcripts,
    speaker_rank_key,
)

SR = 8000  # real JVS is 24 kHz; the sample rate does not matter for selection

#: utterance -> duration (s). 002 / 003 sit exactly on the 3.0 / 6.0 s boundaries.
DURATIONS: dict[str, float] = {
    "VOICEACTRESS100_001": 2.0,
    "VOICEACTRESS100_002": 3.0,
    "VOICEACTRESS100_003": 6.0,
    "VOICEACTRESS100_004": 7.0,
    "VOICEACTRESS100_005": 2.5,
    "VOICEACTRESS100_006": 4.5,
}

FEMALES = ["jvs001", "jvs003", "jvs005", "jvs007", "jvs009", "jvs011"]
MALES = ["jvs002", "jvs004", "jvs006", "jvs008", "jvs010", "jvs012"]
#: Has no long (> 6 s) utterance -> not eligible under the "all three buckets" rule.
NO_LONG = "jvs011"


def _write_speaker(root: Path, spk: str, *, durations: dict[str, float]) -> None:
    sub = root / spk / "parallel100"
    wav_dir = sub / "wav24kHz16bit"
    wav_dir.mkdir(parents=True)
    lines = []
    for i, (utt, dur) in enumerate(sorted(durations.items())):
        rng = np.random.RandomState(
            int(hashlib.sha256(f"{spk}:{utt}".encode()).hexdigest()[:8], 16)
        )
        wav = (0.1 * rng.standard_normal(int(round(dur * SR)))).astype(np.float32)
        sf.write(str(wav_dir / f"{utt}.wav"), wav, SR, subtype="PCM_16")
        lines.append(f"{utt}:{spk}の発話{i}です。")
    # A transcript line whose wav is missing (real JVS has a few) and a wav without text.
    lines.append("VOICEACTRESS100_099:音声の無い行。")
    sf.write(str(wav_dir / "VOICEACTRESS100_098.wav"), np.zeros(SR * 4, np.float32), SR)
    (sub / "transcripts_utf8.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_fake_jvs(base: Path) -> Path:
    root = base / "jvs_ver1"
    root.mkdir(parents=True)
    rows = ["speaker Male_or_Female minf0[Hz] maxf0[Hz]"]
    for spk in sorted(FEMALES + MALES):
        gender = "F" if spk in FEMALES else "M"
        rows.append(
            f"{spk} {gender} {150 if gender == 'F' else 70} {600 if gender == 'F' else 250}"
        )
        durs = dict(DURATIONS)
        if spk == NO_LONG:
            del durs["VOICEACTRESS100_004"]
        _write_speaker(root, spk, durations=durs)
    (root / "gender_f0range.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


@pytest.fixture()
def jvs_root(tmp_path: Path) -> Path:
    return make_fake_jvs(tmp_path / "raw")


# --------------------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("dur", "bucket"),
    [(0.5, "short"), (2.999, "short"), (3.0, "mid"), (4.5, "mid"), (6.0, "mid"), (6.001, "long")],
)
def test_duration_bucket_boundaries(dur: float, bucket: str) -> None:
    assert duration_bucket(dur) == bucket


def test_read_gender_f0range_with_and_without_header(tmp_path: Path) -> None:
    with_header = tmp_path / "a.txt"
    with_header.write_text(
        "﻿speaker Male_or_Female minf0[Hz] maxf0[Hz]\r\njvs001 M 70 250\r\n\r\njvs002 F 150 600\r\n",
        encoding="utf-8",
    )
    no_header = tmp_path / "b.txt"
    no_header.write_text("jvs001\tM\t70\t250\njvs002 f 150 600\n", encoding="utf-8")
    for p in (with_header, no_header):
        spk = read_gender_f0range(p)
        assert sorted(spk) == ["jvs001", "jvs002"]
        assert spk["jvs001"].gender == "M"
        assert spk["jvs002"].gender == "F"
        assert (spk["jvs001"].f0_min_hz, spk["jvs001"].f0_max_hz) == (70.0, 250.0)


def test_read_gender_f0range_rejects_unknown_gender(tmp_path: Path) -> None:
    p = tmp_path / "g.txt"
    p.write_text("jvs001 X 70 250\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_gender_f0range(p)


def test_read_transcripts_splits_on_first_colon_and_strips_bom(tmp_path: Path) -> None:
    p = tmp_path / "t.txt"
    p.write_text(
        "﻿VOICEACTRESS100_001:時刻は10:30です。\r\n\nVOICEACTRESS100_002:二行目。\n",
        encoding="utf-8",
    )
    tr = read_transcripts(p)
    assert tr == {
        "VOICEACTRESS100_001": "時刻は10:30です。",
        "VOICEACTRESS100_002": "二行目。",
    }


def test_find_jvs_root_accepts_root_or_its_parent(jvs_root: Path, tmp_path: Path) -> None:
    assert find_jvs_root(jvs_root) == jvs_root
    assert find_jvs_root(jvs_root.parent) == jvs_root
    with pytest.raises(FileNotFoundError):
        find_jvs_root(tmp_path / "nowhere")


def test_speaker_rank_key_is_sha256_of_seed_and_speaker() -> None:
    assert speaker_rank_key(7, "jvs001") == hashlib.sha256(b"7:jvs001").hexdigest()


# --------------------------------------------------------------------------- building


def _expected_speakers(gender_pool: list[str], n: int, seed: int) -> list[str]:
    eligible = [s for s in gender_pool if s != NO_LONG]
    ranked = sorted(eligible, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    return sorted(ranked[:n])


def test_build_selects_equal_genders_and_one_clip_per_bucket(jvs_root: Path) -> None:
    ref = build_jvs_reference_set(jvs_root, speakers_per_gender=2)
    assert ref.name == REFERENCE_SET_NAME == "jvs_unseen_v1"
    assert len(ref.clips) == 2 * 2 * 3

    by_spk: dict[str, list[str]] = {}
    genders: dict[str, str] = {}
    for c in ref.clips:
        by_spk.setdefault(c.speaker, []).append(str(c.duration_bucket))
        genders[c.speaker] = c.gender
    assert sorted(genders.values()) == ["F", "F", "M", "M"]
    for buckets in by_spk.values():
        assert sorted(buckets) == ["long", "mid", "short"]

    females = sorted(s for s, g in genders.items() if g == "F")
    males = sorted(s for s, g in genders.items() if g == "M")
    assert females == _expected_speakers(FEMALES, 2, DEFAULT_SEED)
    assert males == _expected_speakers(MALES, 2, DEFAULT_SEED)


def test_clip_fields(jvs_root: Path) -> None:
    ref = build_jvs_reference_set(jvs_root, speakers_per_gender=1)
    for c in ref.clips:
        utt = c.meta["utterance_id"]
        assert c.id == f"{c.speaker}-{utt}"
        assert c.path == f"{c.speaker}/parallel100/wav24kHz16bit/{utt}.wav"
        audio = jvs_root / c.path
        assert audio.is_file()
        assert c.audio_sha256 == hashlib.sha256(audio.read_bytes()).hexdigest()
        assert c.quality == "studio"
        assert c.source == JVS_SOURCE == "jvs_ver1"
        assert c.text == f"{c.speaker}の発話{sorted(DURATIONS).index(utt)}です。"
        assert c.duration_s == pytest.approx(DURATIONS[utt])
        assert c.duration_bucket == duration_bucket(DURATIONS[utt])
        # Never the wav without a transcript nor the transcript without a wav.
        assert utt not in {"VOICEACTRESS100_098", "VOICEACTRESS100_099"}


def test_boundary_durations_are_mid(jvs_root: Path) -> None:
    ref = build_jvs_reference_set(jvs_root, speakers_per_gender=5)
    for c in ref.clips:
        if c.meta["utterance_id"] in {"VOICEACTRESS100_002", "VOICEACTRESS100_003"}:
            assert c.duration_bucket == "mid"


def test_set_license_and_meta(jvs_root: Path) -> None:
    ref = build_jvs_reference_set(jvs_root, speakers_per_gender=2, seed=11)
    assert "再配布" in ref.license
    assert "JVS" in ref.license
    assert ref.meta["seed"] == 11
    assert ref.meta["speakers_per_gender"] == 2
    assert ref.meta["clips_per_bucket"] == 1
    assert ref.meta["duration_buckets_s"] == {
        "short": [0.0, 3.0],
        "mid": [3.0, 6.0],
        "long": [6.0, None],
    }
    assert "selection" in ref.meta
    assert sorted(ref.meta["selected_speakers"]) == ["F", "M"]


def test_build_is_deterministic_and_seed_dependent(jvs_root: Path) -> None:
    a = build_jvs_reference_set(jvs_root, speakers_per_gender=2, seed=1)
    b = build_jvs_reference_set(jvs_root.parent, speakers_per_gender=2, seed=1)
    assert a.to_dict() == b.to_dict()
    selections = {
        tuple(c.id for c in build_jvs_reference_set(jvs_root, speakers_per_gender=2, seed=s).clips)
        for s in range(6)
    }
    assert len(selections) > 1


def test_speaker_missing_a_bucket_is_skipped(jvs_root: Path) -> None:
    ref = build_jvs_reference_set(jvs_root, speakers_per_gender=5)
    speakers = {c.speaker for c in ref.clips}
    assert NO_LONG not in speakers
    assert len(speakers) == 10
    assert ref.meta["skipped_speakers"] == {NO_LONG: ["long"]}


def test_not_enough_eligible_speakers_raises(jvs_root: Path) -> None:
    with pytest.raises(ValueError, match="F"):
        build_jvs_reference_set(jvs_root, speakers_per_gender=6)


def test_clips_per_bucket_requires_enough_utterances(jvs_root: Path) -> None:
    with pytest.raises(ValueError):
        build_jvs_reference_set(jvs_root, speakers_per_gender=1, clips_per_bucket=2)


def test_without_text(jvs_root: Path) -> None:
    ref = build_jvs_reference_set(jvs_root, speakers_per_gender=1, include_text=False)
    assert all(c.text is None for c in ref.clips)


def test_roundtrip_through_manifest_io(jvs_root: Path, tmp_path: Path) -> None:
    ref = build_jvs_reference_set(jvs_root, speakers_per_gender=2)
    out = tmp_path / "jvs_unseen_v1.json"
    save_reference_set(ref, out)
    loaded = load_reference_set(out)
    assert loaded.content_sha256() == ref.content_sha256()
    assert loaded.clips == ref.clips
