"""Tests for hojo_jp.eval.sets.jsut (JSUT basic5000 + jsut-label hand-checked kana).

The fixture ``fixtures/sets/jsut/basic5000_fake.yaml`` reproduces the layout of
jsut-label ``text_kana/basic5000.yaml`` with hand-written sentences (no JSUT text).
No test touches the network: downloads go through a monkeypatched ``urlopen``.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import pytest

from hojo_jp.eval.manifest import load_eval_set
from hojo_jp.eval.sets import jsut

FIXTURE = Path(__file__).parent / "fixtures" / "sets" / "jsut" / "basic5000_fake.yaml"


@pytest.fixture()
def raw() -> bytes:
    return FIXTURE.read_bytes()


# --- constants ---------------------------------------------------------------------------


def test_url_is_pinned_to_a_commit() -> None:
    assert len(jsut.JSUT_LABEL_COMMIT) == 40
    assert jsut.JSUT_LABEL_COMMIT in jsut.BASIC5000_URL
    assert jsut.BASIC5000_URL.startswith("https://raw.githubusercontent.com/sarulab-speech/")
    assert jsut.BASIC5000_URL.endswith("/text_kana/basic5000.yaml")
    assert jsut.BASIC5000_SHA256 is not None and len(jsut.BASIC5000_SHA256) == 64
    assert jsut.EXPECTED_N_ITEMS == 5000


# --- parser --------------------------------------------------------------------------------


def test_parse_text_kana_yaml(raw: bytes) -> None:
    d = jsut.parse_text_kana_yaml(raw.decode("utf-8"))
    assert list(d) == [f"BASIC5000_000{i}" for i in range(1, 6)]
    assert d["BASIC5000_0001"]["kana_level2"] == "ねこをこたつでみかけました"
    assert d["BASIC5000_0003"]["comment"] == "架空の注記です"
    # A value with an inner space is kept verbatim.
    assert d["BASIC5000_0003"]["text_level2"] == "駅前の ヴァイオリン教室へ通う。"


def test_parser_agrees_with_pyyaml(raw: bytes) -> None:
    yaml = pytest.importorskip("yaml")
    assert jsut.parse_text_kana_yaml(raw.decode("utf-8")) == yaml.safe_load(raw)


def test_parser_accepts_crlf_and_trailing_blank_lines() -> None:
    text = "BASIC5000_0001:\r\n  text_level2: あ\r\n\r\n"
    assert jsut.parse_text_kana_yaml(text) == {"BASIC5000_0001": {"text_level2": "あ"}}


@pytest.mark.parametrize(
    "text",
    [
        "  text_level2: あ\n",  # field before any id
        "BASIC5000_0001:\n  text_level2: 'あ'\n",  # quoted scalar (not supported)
        "BASIC5000_0001:\n  text_level2: |\n    あ\n",  # block scalar
        "BASIC5000_0001:\n  text_level2: あ\n  text_level2: い\n",  # duplicate field
        "BASIC5000_0001:\n  a: x\nBASIC5000_0001:\n  a: y\n",  # duplicate id
        "BASIC5000_0001:\n    text_level2: あ\n",  # unexpected indent
        "BASIC5000_0001:\n  text_level2: あ # c\n",  # inline comment
        "BASIC5000_0001:\n  text_level2:\n",  # empty value
    ],
)
def test_parser_rejects_unsupported_yaml(text: str) -> None:
    with pytest.raises(ValueError):
        jsut.parse_text_kana_yaml(text)


def test_parse_basic5000_entries(raw: bytes) -> None:
    entries = jsut.parse_basic5000(raw.decode("utf-8"))
    assert [e.id for e in entries][:2] == ["BASIC5000_0001", "BASIC5000_0002"]
    e3 = entries[2]
    assert e3.text_level1 == "駅前の ヴァイオリン教室に通う。"
    assert e3.text_level2 == "駅前の ヴァイオリン教室へ通う。"
    assert e3.comment == "架空の注記です"
    assert entries[0].comment is None


def test_parse_basic5000_requires_fields() -> None:
    with pytest.raises(ValueError, match="kana_level2"):
        jsut.parse_basic5000("BASIC5000_0001:\n  text_level2: あ\n")


def test_parse_basic5000_rejects_bad_id() -> None:
    text = "BASIC0001:\n" + "".join(f"  {f}: あ\n" for f in jsut.REQUIRED_FIELDS)
    with pytest.raises(ValueError, match="id"):
        jsut.parse_basic5000(text)


# --- kana normalization ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kana", "expected"),
    [
        # hiragana -> katakana; jsut-label kana is already the pronounced form (は -> わ).
        ("きょーわ", "キョーワ"),
        # を stays ヲ (pyopenjtalk g2p(kana=True) also writes ヲ).
        ("ねこを", "ネコヲ"),
        # 、(pause) ？ (question) and spaces are dropped; ー is kept.
        ("きょーわ、とーきょーですか？", "キョーワトーキョーデスカ"),
        ("えきまえの ばいおりん", "エキマエノバイオリン"),
        # ゔ -> ヴ (not mapped to バ行; pyopenjtalk keeps ヴ too).
        ("ゔぁいおりん", "ヴァイオリン"),
        # Small kana and っ / ん are kept.
        ("みっつ、きゃん", "ミッツキャン"),
        # Already katakana / full-width ASCII punctuation via NFKC.
        ("テスト!", "テスト"),
    ],
)
def test_normalize_jsut_kana(kana: str, expected: str) -> None:
    assert jsut.normalize_jsut_kana(kana) == expected


@pytest.mark.parametrize("kana", ["", "、？", "ねこA", "ねこ1", "猫"])
def test_normalize_jsut_kana_rejects_non_kana(kana: str) -> None:
    with pytest.raises(ValueError):
        jsut.normalize_jsut_kana(kana)


# --- category ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("箱が３つ届いた。", "number"),
        ("2020年に始まった。", "number"),
        ("一緒に行こう。", "normal"),  # kanji numerals are not used (too ambiguous)
        ("猫をこたつで見かけました。", "normal"),
    ],
)
def test_categorize(text: str, category: str) -> None:
    assert jsut.categorize(text) == category


# --- items / set ---------------------------------------------------------------------------


def test_entry_to_item(raw: bytes) -> None:
    entries = jsut.parse_basic5000(raw.decode("utf-8"))
    it = jsut.entry_to_item(entries[0])
    assert it.id == "BASIC5000_0001"
    assert it.text == "猫をこたつで見かけました。"
    assert it.reading == "ネコヲコタツデミカケマシタ"
    assert it.category == "normal"
    assert it.subset == "basic5000"
    assert it.source == "jsut_ver1.1/basic5000 + jsut-label"
    assert it.target_audio == "jsut_ver1.1/basic5000/wav/BASIC5000_0001.wav"
    assert it.meta == {}


def test_entry_to_item_uses_level2_and_records_differences(raw: bytes) -> None:
    e3 = jsut.parse_basic5000(raw.decode("utf-8"))[2]
    it = jsut.entry_to_item(e3)
    # text_level2 = what the speaker actually read (matches target_audio).
    assert it.text == "駅前の ヴァイオリン教室へ通う。"
    assert it.reading == "エキマエノヴァイオリンキョーシツエカヨウ"
    assert it.meta == {
        "jsut_transcript": "駅前の ヴァイオリン教室に通う。",
        "comment": "架空の注記です",
    }


def test_kana_level3_recorded_only_when_reading_differs() -> None:
    fields = {f: "あ" for f in jsut.REQUIRED_FIELDS}
    fields.update(text_level2="亜", kana_level2="ああ", kana_level3="あ、あ")
    same = jsut.JsutLabelEntry(id="BASIC5000_0009", **fields)
    assert "kana_level3" not in jsut.entry_to_item(same).meta
    fields.update(kana_level3="あい")
    diff = jsut.JsutLabelEntry(id="BASIC5000_0009", **fields)
    assert jsut.entry_to_item(diff).meta["kana_level3"] == "アイ"


def test_number_category_from_text(raw: bytes) -> None:
    items = [jsut.entry_to_item(e) for e in jsut.parse_basic5000(raw.decode("utf-8"))]
    assert {it.id: it.category for it in items}["BASIC5000_0004"] == "number"


def test_select_entries_limit_and_seed(raw: bytes) -> None:
    entries = jsut.parse_basic5000(raw.decode("utf-8"))
    assert jsut.select_entries(entries) == entries
    assert [e.id for e in jsut.select_entries(entries, limit=2)] == [
        "BASIC5000_0001",
        "BASIC5000_0002",
    ]
    a = jsut.select_entries(entries, limit=3, seed=7)
    b = jsut.select_entries(entries, limit=3, seed=7)
    assert a == b and len(a) == 3
    assert [e.id for e in a] == sorted(e.id for e in a)  # id order is kept
    assert jsut.select_entries(entries, limit=99, seed=1) == entries
    with pytest.raises(ValueError):
        jsut.select_entries(entries, limit=0)


def test_build_eval_set(raw: bytes) -> None:
    es = jsut.build_eval_set(raw)
    assert es.name == "jsut_basic5000"
    assert len(es.items) == 5
    assert "CC-BY-SA 4.0" in es.license and "jsut-label" in es.license
    assert "JSUT" in es.license
    m = es.meta
    assert m["source_url"] == jsut.BASIC5000_URL
    assert m["commit"] == jsut.JSUT_LABEL_COMMIT
    assert m["file_sha256"] == hashlib.sha256(raw).hexdigest()
    assert m["n_total"] == 5
    assert m["selection"] == {"limit": None, "seed": None}
    assert m["text_field"] == "text_level2" and m["reading_field"] == "kana_level2"


def test_build_eval_set_subset_changes_content_hash(raw: bytes) -> None:
    full = jsut.build_eval_set(raw)
    sub = jsut.build_eval_set(raw, limit=2, seed=0)
    assert len(sub.items) == 2
    assert sub.meta["selection"] == {"limit": 2, "seed": 0}
    assert sub.content_sha256() != full.content_sha256()
    assert jsut.build_eval_set(raw).content_sha256() == full.content_sha256()


# --- network side (mocked) ---------------------------------------------------------------


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _patch_urlopen(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    calls: list[str] = []

    def fake_urlopen(url: str, timeout: float = 0) -> _FakeResponse:
        calls.append(url)
        return _FakeResponse(payload)

    monkeypatch.setattr(jsut.urllib.request, "urlopen", fake_urlopen)
    return calls


def test_download_verifies_sha256(monkeypatch: pytest.MonkeyPatch, raw: bytes) -> None:
    calls = _patch_urlopen(monkeypatch, raw)
    good = hashlib.sha256(raw).hexdigest()
    assert jsut.download("https://example.invalid/x", expected_sha256=good) == raw
    assert calls == ["https://example.invalid/x"]
    with pytest.raises(jsut.ChecksumError):
        jsut.download("https://example.invalid/x", expected_sha256="0" * 64)
    # None = not pinned: accepted as is.
    assert jsut.download("https://example.invalid/x", expected_sha256=None) == raw


def test_fetch_uses_and_fills_cache(
    monkeypatch: pytest.MonkeyPatch, raw: bytes, tmp_path: Path
) -> None:
    calls = _patch_urlopen(monkeypatch, raw)
    good = hashlib.sha256(raw).hexdigest()
    cache = tmp_path / "cache" / "basic5000.yaml"
    got = jsut.fetch_basic5000_yaml(
        cache_path=cache, url="https://e.invalid/y", expected_sha256=good
    )
    assert got == raw and cache.read_bytes() == raw and len(calls) == 1
    again = jsut.fetch_basic5000_yaml(
        cache_path=cache, url="https://e.invalid/y", expected_sha256=good
    )
    assert again == raw and len(calls) == 1  # served from cache
    # A corrupted cache is re-downloaded.
    cache.write_bytes(b"broken")
    jsut.fetch_basic5000_yaml(cache_path=cache, url="https://e.invalid/y", expected_sha256=good)
    assert len(calls) == 2 and cache.read_bytes() == raw


def test_main_writes_eval_set(monkeypatch: pytest.MonkeyPatch, raw: bytes, tmp_path: Path) -> None:
    calls = _patch_urlopen(monkeypatch, raw)
    monkeypatch.setattr(jsut, "BASIC5000_SHA256", hashlib.sha256(raw).hexdigest())
    out = tmp_path / "eval" / "jsut_basic5000.json"
    rc = jsut.main(["--out", str(out), "--no-cache", "--limit", "3", "--seed", "1"])
    assert rc == 0 and len(calls) == 1
    es = load_eval_set(out)
    assert len(es.items) == 3
    assert es.meta["selection"] == {"limit": 3, "seed": 1}


def test_main_rejects_checksum_mismatch(
    monkeypatch: pytest.MonkeyPatch, raw: bytes, tmp_path: Path
) -> None:
    _patch_urlopen(monkeypatch, raw)
    monkeypatch.setattr(jsut, "BASIC5000_SHA256", "0" * 64)
    out = tmp_path / "x.json"
    with pytest.raises(jsut.ChecksumError):
        jsut.main(["--out", str(out), "--no-cache"])
    assert not out.exists()


def test_main_from_local_input(tmp_path: Path, raw: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*a: Any, **k: Any) -> None:
        raise AssertionError("network used")

    monkeypatch.setattr(jsut.urllib.request, "urlopen", no_network)
    monkeypatch.setattr(jsut, "BASIC5000_SHA256", hashlib.sha256(raw).hexdigest())
    out = tmp_path / "o.json"
    assert jsut.main(["--input", str(FIXTURE), "--out", str(out)]) == 0
    assert len(load_eval_set(out).items) == 5
