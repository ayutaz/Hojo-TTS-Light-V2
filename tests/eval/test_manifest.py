"""Eval-set manifest: schema, canonical hashing and pinning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hojo_jp.eval.manifest import (
    CATEGORIES,
    EvalItem,
    EvalSet,
    ManifestHashError,
    ReferenceClip,
    ReferenceSet,
    load_eval_set,
    load_reference_set,
    save_eval_set,
    save_reference_set,
)


def _items() -> list[EvalItem]:
    return [
        EvalItem(
            id="n-001",
            text="今日は良い天気です。",
            reading="キョウワヨイテンキデス",
            category="normal",
        ),
        EvalItem(id="d-001", text="価格は1280円です。", category="number", subset="ood"),
    ]


def test_categories_cover_required_kinds() -> None:
    assert set(CATEGORIES) >= {"normal", "number", "proper_noun", "long", "alnum_mixed", "short"}


def test_unknown_category_is_rejected() -> None:
    with pytest.raises(ValueError):
        EvalItem(id="x", text="あ", category="weird")


def test_duplicate_ids_are_rejected() -> None:
    item = _items()[0]
    with pytest.raises(ValueError):
        EvalSet(name="s", version="1", items=(item, item))


def test_hash_is_order_sensitive_and_stable() -> None:
    a = EvalSet(name="s", version="1", items=tuple(_items()))
    b = EvalSet(name="s", version="1", items=tuple(_items()))
    c = EvalSet(name="s", version="1", items=tuple(reversed(_items())))
    assert a.content_sha256() == b.content_sha256()
    assert a.content_sha256() != c.content_sha256()
    assert len(a.content_sha256()) == 64


def test_hash_ignores_description_but_not_text() -> None:
    a = EvalSet(name="s", version="1", items=tuple(_items()), description="x")
    b = EvalSet(name="s", version="1", items=tuple(_items()), description="y")
    assert a.content_sha256() == b.content_sha256()
    changed = [_items()[0], EvalItem(id="d-001", text="価格は1281円です。", category="number")]
    assert (
        EvalSet(name="s", version="1", items=tuple(changed)).content_sha256() != a.content_sha256()
    )


def test_roundtrip_writes_hash_and_verifies(tmp_path: Path) -> None:
    path = tmp_path / "set.json"
    original = EvalSet(name="s", version="1", items=tuple(_items()), license="CC0-1.0")
    save_eval_set(original, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["content_sha256"] == original.content_sha256()
    loaded = load_eval_set(path)
    assert loaded == original
    assert loaded.by_category()["number"][0].id == "d-001"


def test_tampered_manifest_fails_to_load(tmp_path: Path) -> None:
    path = tmp_path / "set.json"
    save_eval_set(EvalSet(name="s", version="1", items=tuple(_items())), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["items"][0]["text"] = "改ざん"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ManifestHashError):
        load_eval_set(path)
    assert load_eval_set(path, verify=False).items[0].text == "改ざん"


def test_expected_hash_pin(tmp_path: Path) -> None:
    path = tmp_path / "set.json"
    s = EvalSet(name="s", version="1", items=tuple(_items()))
    save_eval_set(s, path)
    assert load_eval_set(path, expected_sha256=s.content_sha256()) == s
    with pytest.raises(ManifestHashError):
        load_eval_set(path, expected_sha256="0" * 64)


def test_reference_set_roundtrip(tmp_path: Path) -> None:
    clips = (
        ReferenceClip(
            id="jvs001-p100_001",
            speaker="jvs001",
            gender="M",
            source="jvs",
            path="jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav",
            text="また、東寺のように",
            duration_s=4.2,
            duration_bucket="mid",
            quality="studio",
        ),
    )
    ref = ReferenceSet(name="jvs-unseen", version="1", clips=clips)
    path = tmp_path / "ref.json"
    save_reference_set(ref, path)
    assert load_reference_set(path) == ref
    with pytest.raises(ValueError):
        ReferenceClip(id="x", speaker="s", gender="X", source="jvs", path="a.wav")
