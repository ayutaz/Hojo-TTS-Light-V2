"""CuteTTS-jp compatible eval sets: v3 rebuild / converter, ASR-floor items, fixed sentences."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from hojo_jp.eval.manifest import load_eval_set, save_eval_set
from hojo_jp.eval.sets import cutetts
from hojo_jp.eval.sets.cutetts import (
    CUTETTS_V3_COUNT,
    CUTETTS_V3_SCAN_LIMIT,
    CUTETTS_V3_SEED,
    OUT_OF_DOMAIN,
    PHONETIC,
    build_cutetts_fixed_set,
    build_cutetts_v3,
    build_cutetts_v3_payload,
    convert_asr_floor_items,
    convert_cutetts_eval_json,
    convert_cutetts_payload,
    gol_speaker_hash,
    has_lexical_content,
    normalized_text_key,
    pick_in_domain,
)

REPO = Path(__file__).resolve().parents[2]
FIXED_JSON = REPO / "eval_sets" / "cutetts_jp_fixed" / "cutetts_jp_fixed.json"
KATAKANA = re.compile(r"^[ァ-ヶー]+$")

HEADER = ["game_id", "speaker", "text", "file_path", "duration"]


def _write_tsv(path: Path, rows: list[list[str]]) -> Path:
    lines = ["\t".join(HEADER)] + ["\t".join(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _row(game: str, speaker: str, text: str, name: str, dur: str = "2.5") -> list[str]:
    return [game, speaker, text, f"{game}/{name}", dur]


GOOD = [
    "今日は駅前の本屋で新しい辞書を買ってきたよ。",
    "明日の天気は晴れらしいから洗濯物を干そうか。",
    "その件については後で先生に相談してみます。",
    "図書館で借りた本を返しに行かなくちゃ。",
    "お昼ご飯は駅前の喫茶店で食べることにした。",
    "急いで準備しないと電車に乗り遅れちゃうよ。",
]


# --------------------------------------------------------------------------------------
# text rules (ported from CuteTTS-jp)
# --------------------------------------------------------------------------------------


def test_has_lexical_content_matches_cutetts_rules() -> None:
    assert has_lexical_content("今日は駅前の本屋で辞書を買った。")
    assert not has_lexical_content("ふあぁぁぁぁっ、あぁぁ、ああぁぁぁ！")  # 4+ repeats
    assert not has_lexical_content("短い文。")  # < 8 chars after stripping
    assert not has_lexical_content("あいうえおかきくけこさしすせそ")  # no kanji / katakana
    assert not has_lexical_content("ねえねえねえねえねえ本当")  # low diversity


def test_normalized_text_key_folds_width_and_punctuation() -> None:
    assert normalized_text_key("「ＡＢＣ、です！」") == normalized_text_key("ABCです")
    assert normalized_text_key("そうだね…… ーー") == "そうだね"


def test_gol_speaker_hash_matches_documented_example() -> None:
    assert gol_speaker_hash("女の子") == "E9291C8A0748FB406D1AE76437CCC344"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<rあやせ>綾瀬</r>さんが来た", True),
        ("[n]改行", True),
        ("$s:21;大きな声", True),
        ("90%以上の確率", False),
        ("普通の文です", False),
    ],
)
def test_contains_markup(text: str, expected: bool) -> None:
    assert cutetts.contains_markup(text) is expected


def test_name_placeholder_and_punctuation_only() -> None:
    assert cutetts.has_name_placeholder("%bdくん、おはよう")
    assert not cutetts.has_name_placeholder("90%bdx")
    assert cutetts.is_punctuation_only("……っ！？")
    assert not cutetts.is_punctuation_only("あ……")


# --------------------------------------------------------------------------------------
# in_domain selection (build_eval_set.py::pick_in_domain)
# --------------------------------------------------------------------------------------


def test_pick_in_domain_filters_and_orders_deterministically(tmp_path: Path) -> None:
    generic = gol_speaker_hash("女の子")
    rows = [
        _row("g1", "S1", GOOD[0], "a.ogg"),
        _row("g1", "S1", GOOD[1], "b.ogg"),  # same speaker: at most one of a/b
        _row("g1", "S2", GOOD[2], "c.ogg"),
        _row("g2", generic, GOOD[3], "d.ogg"),  # generic speaker label
        _row("g2", "S3", "短すぎる文です。", "e.ogg"),  # < 16 chars
        _row("g2", "S4", "<rよみ>表層</r>のある文章をここに書いてみました。", "f.ogg"),  # markup
        _row("g2", "S5", "%bdくん、今日は駅前で待ち合わせをしようね。", "g.ogg"),  # placeholder
        _row("g2", "S6", GOOD[4], "h.ogg", dur="n/a"),  # bad duration
        _row("g3", "S7", GOOD[5], "i.ogg"),  # excluded by id below
        _row("g3", "S8", "「" + GOOD[2].replace("。", "！") + "」", "j.ogg"),  # same text key as c
        ["g3", "S9", GOOD[4]],  # < 5 columns
        _row("g3", "S10", GOOD[4], "k.ogg"),
    ]
    tsv = _write_tsv(tmp_path / "metadata.tsv", rows)
    picked = pick_in_domain(
        tsv,
        {"gol:g3:i.ogg"},
        count=10,
        seed=7,
        exclude_texts={normalized_text_key(GOOD[2])},
    )
    ids = [p["utterance_id"] for p in picked]
    assert "gol:g2:d.ogg" not in ids
    assert "gol:g2:e.ogg" not in ids
    assert "gol:g2:f.ogg" not in ids
    assert "gol:g2:g.ogg" not in ids
    assert "gol:g2:h.ogg" not in ids
    assert "gol:g3:i.ogg" not in ids
    assert "gol:g1:c.ogg" not in ids and "gol:g3:j.ogg" not in ids
    assert "gol:g3:k.ogg" in ids
    assert len([i for i in ids if i in ("gol:g1:a.ogg", "gol:g1:b.ogg")]) == 1
    # sha256(seed:utterance_id) order
    keys = [hashlib.sha256(f"7:{i}".encode()).hexdigest() for i in ids]
    assert keys == sorted(keys)
    assert set(picked[0]) == {"utterance_id", "text", "speaker_id", "duration"}
    assert isinstance(picked[0]["duration"], float)


def test_pick_in_domain_respects_count_and_scan_limit(tmp_path: Path) -> None:
    rows = [_row("g", f"S{i}", GOOD[i % len(GOOD)], f"{i}.ogg") for i in range(6)]
    tsv = _write_tsv(tmp_path / "m.tsv", rows)
    assert len(pick_in_domain(tsv, set(), count=3, seed=1)) == 3
    limited = pick_in_domain(tsv, set(), count=10, seed=1, scan_limit=2)
    assert {p["utterance_id"] for p in limited} == {"gol:g:0.ogg", "gol:g:1.ogg"}


# --------------------------------------------------------------------------------------
# build_cutetts_v3
# --------------------------------------------------------------------------------------


def test_v3_defaults_match_cutetts_command() -> None:
    assert (CUTETTS_V3_COUNT, CUTETTS_V3_SEED, CUTETTS_V3_SCAN_LIMIT) == (600, 20260903, 4_000_000)


def _gol(tmp_path: Path) -> Path:
    rows = [_row("g", f"S{i}", GOOD[i], f"{i}.ogg") for i in range(len(GOOD))]
    return _write_tsv(tmp_path / "metadata.tsv", rows)


def test_build_cutetts_v3_without_train_manifest_is_marked(tmp_path: Path) -> None:
    es = build_cutetts_v3(_gol(tmp_path), None, count=4, seed=3)
    subsets = [it.subset for it in es.items]
    assert subsets.count("in_domain") == 4
    assert subsets.count("out_of_domain") == len(OUT_OF_DOMAIN) == 12
    assert subsets.count("phonetic") == len(PHONETIC) == 10
    assert es.meta["matches_cutetts_v3"] is False
    assert "一致しない" in es.meta["note_ja"]
    assert es.meta["train_manifest_sha256"] is None
    assert es.meta["seed"] == 3
    assert (
        es.meta["gol_metadata_sha256"]
        == hashlib.sha256((tmp_path / "metadata.tsv").read_bytes()).hexdigest()
    )


def test_build_cutetts_v3_excludes_train_ids_and_texts(tmp_path: Path) -> None:
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({"utterance_id": "gol:g:0.ogg", "text_raw": "x"}, ensure_ascii=False)
        + "\n\n"
        + json.dumps(
            {"utterance_id": "other", "text_raw": "「" + GOOD[1] + "」"}, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
    es = build_cutetts_v3(_gol(tmp_path), manifest, count=4, seed=3)
    texts = {it.text for it in es.items if it.subset == "in_domain"}
    assert GOOD[0] not in texts and GOOD[1] not in texts
    assert es.meta["train_manifest_sha256"] is not None
    assert es.meta["train_manifest_utterances"] == 2


def test_build_cutetts_v3_raises_when_candidates_run_out(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="候補が足りない"):
        build_cutetts_v3(_gol(tmp_path), None, count=50, seed=3)


def test_rebuild_payload_roundtrips_through_converter(tmp_path: Path) -> None:
    payload = build_cutetts_v3_payload(_gol(tmp_path), None, count=4, seed=3)
    assert payload["seed"] == 3 and set(payload["subsets"]) == {
        "in_domain",
        "out_of_domain",
        "phonetic",
    }
    path = tmp_path / "eval_set_v3.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    from_file = convert_cutetts_eval_json(path)
    built = build_cutetts_v3(_gol(tmp_path), None, count=4, seed=3)
    assert [it.to_dict() for it in from_file.items] == [it.to_dict() for it in built.items]


# --------------------------------------------------------------------------------------
# convert_cutetts_eval_json
# --------------------------------------------------------------------------------------


def _cutetts_json(tmp_path: Path) -> Path:
    payload = {
        "version": 2,
        "seed": 20260903,
        "created_for": "S0",
        "note": "n",
        "subsets": {
            "in_domain": [
                {
                    "utterance_id": "gol:g:a.ogg",
                    "text": GOOD[0],
                    "speaker_id": "S1",
                    "duration": 2.0,
                },
                {
                    "utterance_id": "gol:g:b.ogg",
                    "text": GOOD[1],
                    "speaker_id": "S2",
                    "duration": 3.5,
                },
            ],
            "out_of_domain": [{"text": t} for t in OUT_OF_DOMAIN],
            "phonetic": [{"text": t} for t in PHONETIC],
        },
    }
    path = tmp_path / "eval_set_v3.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_convert_maps_ids_subsets_and_categories(tmp_path: Path) -> None:
    path = _cutetts_json(tmp_path)
    es = convert_cutetts_eval_json(path)
    ids = [it.id for it in es.items]
    assert ids[:2] == ["in_domain-000", "in_domain-001"]
    assert "out_of_domain-011" in ids and "phonetic-009" in ids
    cats = {it.subset: it.category for it in es.items}
    assert cats == {"in_domain": "normal", "out_of_domain": "number", "phonetic": "phonetic"}
    first = es.items[0]
    assert first.speaker == "S1"
    assert first.meta["utterance_id"] == "gol:g:a.ogg"
    assert first.meta["duration"] == 2.0
    assert first.reading is None
    assert es.meta["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert es.meta["source_version"] == 2
    assert es.meta["source_seed"] == 20260903


def test_convert_fixed_subsets_equal_the_fixed_set(tmp_path: Path) -> None:
    es = convert_cutetts_eval_json(_cutetts_json(tmp_path))
    fixed = build_cutetts_fixed_set()
    converted = [it.to_dict() for it in es.items if it.subset != "in_domain"]
    assert converted == [it.to_dict() for it in fixed.items]


def test_convert_unknown_subset_raises() -> None:
    with pytest.raises(ValueError, match="subset"):
        convert_cutetts_payload({"subsets": {"weird": [{"text": "あ"}]}})


def test_convert_unknown_fixed_text_has_no_reading() -> None:
    es = convert_cutetts_payload({"subsets": {"out_of_domain": [{"text": "知らない文です。"}]}})
    assert es.items[0].reading is None and es.items[0].id == "out_of_domain-000"


# --------------------------------------------------------------------------------------
# fixed set (Apache-2.0 sentences from build_eval_set.py)
# --------------------------------------------------------------------------------------


def test_fixed_set_contents() -> None:
    es = build_cutetts_fixed_set()
    assert len(es.items) == 22
    assert [it.id for it in es.items][:2] == ["out_of_domain-000", "out_of_domain-001"]
    assert "Apache-2.0" in es.license
    for it in es.items:
        assert it.reading and KATAKANA.match(it.reading), it.id
        for alt in it.meta.get("alternatives", []):
            assert KATAKANA.match(alt) and alt != it.reading, it.id
    texts = [it.text for it in es.items]
    assert "father" not in texts and all("е" not in t for t in texts)


def test_fixed_set_json_in_repo_is_current() -> None:
    stored = load_eval_set(FIXED_JSON)
    assert stored.content_sha256() == build_cutetts_fixed_set().content_sha256()


def test_fixed_set_save_load_roundtrip(tmp_path: Path) -> None:
    es = build_cutetts_fixed_set()
    save_eval_set(es, tmp_path / "f.json")
    assert load_eval_set(tmp_path / "f.json").content_sha256() == es.content_sha256()


# --------------------------------------------------------------------------------------
# ASR floor items.json (measure_asr_floor.py --build)
# --------------------------------------------------------------------------------------


def _items_json(tmp_path: Path) -> Path:
    items = [
        {
            "group": "plain",
            "game_id": "abcdef0123",
            "wav": "abcdef01_0001.wav",
            "text": GOOD[0],
            "sample_rate": 48000,
            "seconds": 2.0,
        },
        {
            "group": "digit",
            "game_id": "abcdef0123",
            "wav": "abcdef01_0002.wav",
            "text": "3時に会おう",
            "sample_rate": 48000,
            "seconds": 1.5,
        },
        {
            "group": "plain",
            "game_id": "ffff000011",
            "wav": "ffff0000_0003.wav",
            "text": GOOD[1],
            "sample_rate": 44100,
            "seconds": 3.0,
        },
    ]
    path = tmp_path / "items.json"
    path.write_text(
        json.dumps({"seed": 20260831, "items": items}, ensure_ascii=False), encoding="utf-8"
    )
    return path


def test_convert_asr_floor_items(tmp_path: Path) -> None:
    path = _items_json(tmp_path)
    es = convert_asr_floor_items(path)
    assert [it.id for it in es.items] == ["plain-000", "digit-000", "plain-001"]
    assert [it.category for it in es.items] == ["normal", "number", "normal"]
    assert [it.subset for it in es.items] == ["plain", "digit", "plain"]
    assert es.items[0].target_audio == "data/eval/asr_floor/abcdef01_0001.wav"
    assert es.items[1].meta["row_index"] == 1
    assert es.items[1].meta["game_id"] == "abcdef0123"
    assert es.meta["source_seed"] == 20260831
    assert es.meta["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    other = convert_asr_floor_items(path, audio_prefix="floor")
    assert other.items[0].target_audio == "floor/abcdef01_0001.wav"


def test_convert_asr_floor_unknown_group_raises(tmp_path: Path) -> None:
    path = tmp_path / "items.json"
    path.write_text(
        json.dumps({"items": [{"group": "x", "wav": "a.wav", "text": "あ"}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="group"):
        convert_asr_floor_items(path)
