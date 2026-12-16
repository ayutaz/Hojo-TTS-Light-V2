"""hojo_ja_cat_v1: the hand-written per-category eval set (CC0-1.0)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from hojo_jp.eval.manifest import EvalSet, load_eval_set, save_eval_set
from hojo_jp.eval.sets import hojo_cat
from hojo_jp.eval.sets.hojo_cat import (
    CATEGORY_ORDER,
    N_PER_CATEGORY,
    SENTENCES,
    build_hojo_cat_set,
    compare_key,
    short_length,
)
from hojo_jp.text.kana import normalize_kana

REPO_JSON = (
    Path(__file__).resolve().parents[2] / "eval_sets" / "hojo_ja_cat_v1" / "hojo_ja_cat_v1.json"
)

#: Katakana (ァ..ン, i.e. without ヴ ヵ ヶ ヷ-ヺ) and the long-vowel mark only.
KANA_RE = re.compile(r"^[ァ-ンー]+$")
#: Kanji numerals or digits (half / full width).
DIGIT_RE = re.compile(r"[0-9０-９〇一二三四五六七八九十百千万億]")
ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")


@pytest.fixture(scope="module")
def eval_set() -> EvalSet:
    return build_hojo_cat_set()


def test_set_header(eval_set: EvalSet) -> None:
    assert eval_set.name == "hojo_ja_cat_v1"
    assert eval_set.version == "1"
    assert eval_set.license == "CC0-1.0"


def test_counts_per_category(eval_set: EvalSet) -> None:
    assert CATEGORY_ORDER == ("normal", "number", "proper_noun", "long", "alnum_mixed", "short")
    assert N_PER_CATEGORY == 20
    by_cat = eval_set.by_category()
    assert set(by_cat) == set(CATEGORY_ORDER)
    for cat in CATEGORY_ORDER:
        assert len(by_cat[cat]) == 20, cat
    assert len(eval_set.items) == 120


def test_ids_subset_source(eval_set: EvalSet) -> None:
    ids = [it.id for it in eval_set.items]
    assert len(ids) == len(set(ids))
    for cat in CATEGORY_ORDER:
        got = [it.id for it in eval_set.items if it.category == cat]
        assert got == [f"{cat}-{i:03d}" for i in range(20)]
    for it in eval_set.items:
        assert it.subset == "main"
        assert it.source == "handwritten"


def test_texts_are_unique(eval_set: EvalSet) -> None:
    texts = [it.text for it in eval_set.items]
    assert len(texts) == len(set(texts))
    for t in texts:
        assert t == t.strip() and t


def test_every_item_has_katakana_reading(eval_set: EvalSet) -> None:
    for it in eval_set.items:
        assert it.reading, it.id
        assert KANA_RE.match(it.reading), (it.id, it.reading)
        # Already in normalize_kana form (no ヴ / rare kana, nothing dropped).
        assert normalize_kana(it.reading) == it.reading, it.id
        # Pronunciation form: づ / ぢ are written ズ / ジ (as pyopenjtalk does).
        assert not set(it.reading) & set("ヅヂ"), it.id


def test_alternatives_follow_the_same_rules(eval_set: EvalSet) -> None:
    n_alt = 0
    for it in eval_set.items:
        alts = it.meta.get("alternatives")
        if alts is None:
            continue
        assert isinstance(alts, list) and alts, it.id
        assert len(alts) == len(set(alts)), it.id
        for a in alts:
            n_alt += 1
            assert KANA_RE.match(a), (it.id, a)
            assert normalize_kana(a) == a, (it.id, a)
            assert not set(a) & set("ヅヂ"), (it.id, a)
            assert a != it.reading, it.id
    assert n_alt > 0


def test_long_is_60_to_150_chars(eval_set: EvalSet) -> None:
    for it in eval_set.by_category()["long"]:
        assert 60 <= len(it.text) <= 150, (it.id, len(it.text))


def test_short_length_rule() -> None:
    # Punctuation, brackets and spaces are not counted; everything else is.
    assert short_length("はい。") == 2
    assert short_length("えっ、何？") == 3
    assert short_length("待って！") == 3
    assert short_length("「うん」") == 2


def test_short_is_1_to_6_chars(eval_set: EvalSet) -> None:
    for it in eval_set.by_category()["short"]:
        assert 1 <= short_length(it.text) <= 6, (it.id, it.text)


def test_number_items_contain_numerals(eval_set: EvalSet) -> None:
    for it in eval_set.by_category()["number"]:
        assert DIGIT_RE.search(it.text), it.id


def test_number_items_cover_both_numeral_kinds(eval_set: EvalSet) -> None:
    texts = [it.text for it in eval_set.by_category()["number"]]
    assert sum(bool(re.search(r"[0-9]", t)) for t in texts) >= 8
    assert sum(bool(re.search(r"[一二三四五六七八九十百千]", t)) for t in texts) >= 4


def test_alnum_items_contain_ascii_letters(eval_set: EvalSet) -> None:
    for it in eval_set.by_category()["alnum_mixed"]:
        assert ASCII_ALPHA_RE.search(it.text), it.id


def test_sentences_table_matches_items(eval_set: EvalSet) -> None:
    assert tuple(SENTENCES) == CATEGORY_ORDER
    items = iter(eval_set.items)
    for cat in CATEGORY_ORDER:
        for s in SENTENCES[cat]:
            it = next(items)
            assert (it.text, it.reading) == (s.text, s.reading)
            assert it.meta.get("alternatives", []) == list(s.alternatives)


def test_compare_key_normalizes() -> None:
    assert compare_key("とーきょーえ、いきます。") == "トーキョーエイキマス"
    assert compare_key("ヴァイオリン？") == "バイオリン"
    assert compare_key("トーキョー") == compare_key("トーキョー。")


def test_module_does_not_import_frontends_eagerly() -> None:
    src = Path(hojo_cat.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^(import|from) (pyopenjtalk|pymecari)", src, flags=re.M)


def test_roundtrip_matches_repo_json(eval_set: EvalSet, tmp_path: Path) -> None:
    out = tmp_path / "hojo_ja_cat_v1.json"
    save_eval_set(eval_set, out)
    loaded = load_eval_set(out)
    repo = load_eval_set(REPO_JSON)
    assert loaded.content_sha256() == repo.content_sha256() == eval_set.content_sha256()
    assert out.read_bytes() == REPO_JSON.read_bytes()


def test_pyopenjtalk_reading_is_comparable() -> None:
    pytest.importorskip("pyopenjtalk")
    got = hojo_cat.auto_readings(["東京へ行きます。"], tools=("pyopenjtalk",))
    assert got["pyopenjtalk"] == ["トーキョーエイキマス"]
