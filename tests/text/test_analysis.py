"""Analysis: accent phrases and JSON / JSONL round trips (no pymecari needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hojo_jp.text import SCHEMA_VERSION, Analysis, Override, read_jsonl, write_jsonl


def test_round_trip_dict(handmade: dict[str, Analysis]) -> None:
    for a in handmade.values():
        assert Analysis.from_dict(a.to_dict()) == a


def test_round_trip_json_keeps_overrides(handmade: dict[str, Analysis]) -> None:
    a = handmade["kyou"].with_overrides([Override(surface="天気", pron="てんき", accent=0)])
    b = Analysis.from_json(a.to_json())
    assert b == a
    assert b.overrides == (Override(surface="天気", pron="てんき", accent=0),)


def test_json_is_one_line_and_not_ascii_escaped(handmade: dict[str, Analysis]) -> None:
    line = handmade["kyou"].to_json()
    assert "\n" not in line
    assert "今日" in line


def test_jsonl(tmp_path: Path, handmade: dict[str, Analysis]) -> None:
    path = tmp_path / "a.jsonl"
    items = list(handmade.values())
    write_jsonl(path, items)
    assert len(path.read_text(encoding="utf-8").splitlines()) == len(items)
    assert list(read_jsonl(path)) == items


def test_newer_schema_is_rejected(handmade_dicts: dict[str, dict[str, Any]]) -> None:
    d = dict(handmade_dicts["kyou"], schema=SCHEMA_VERSION + 1)
    with pytest.raises(ValueError, match="schema"):
        Analysis.from_dict(d)


def test_frontend_metadata(handmade: dict[str, Analysis]) -> None:
    fe = handmade["kyou"].frontend
    assert fe.model == "prons_pitch"
    assert fe.release == "models-20261212"
    assert fe.sha256 is not None and len(fe.sha256) == 64


def test_accent_phrases(handmade: dict[str, Analysis]) -> None:
    phrases = handmade["kyou"].accent_phrases()
    assert [p.moras for p in phrases] == [
        ("キョ", "ー", "ワ"),
        ("イ", "ー"),
        ("テ", "ン", "キ", "デ", "ス", "ネ"),
    ]
    assert [p.accent for p in phrases] == [1, 1, 1]
    year = handmade["year"].accent_phrases()
    assert [p.accent for p in year] == [2, 1, 2]
    assert [p.token_indices for p in year] == [(0,), (0,), (0, 1)]


def test_unknown_accent_phrase(handmade: dict[str, Analysis]) -> None:
    assert handmade["unknown"].accent_phrases()[0].accent is None
    assert handmade["unknown"].has_unknown_accent
    assert not handmade["kyou"].has_unknown_accent


def test_token_views(handmade: dict[str, Analysis]) -> None:
    t = handmade["kyou"].tokens[0]
    assert t.surface == "今日"
    assert t.pron == "キョー"
    assert t.phrases == (0,)
    assert handmade["kyou"].tokens[-1].pron == ""
    assert handmade["kyou"].tokens[-1].is_pause


def test_mecari_nucleus_beyond_part_is_clamped() -> None:
    # pymecari clamps a part's accent to its mora count.
    a = Analysis.from_dict(
        {
            "text": "x",
            "frontend": {"name": "mecari", "model": "prons_pitch"},
            "tokens": [
                {
                    "surface": "x",
                    "start": 0,
                    "end": 1,
                    "parts": [{"pron": "え", "phrase": 0, "accent": 3}],
                }
            ],
        }
    )
    assert a.accent_phrases()[0].accent == 1


def test_analyze_without_pymecari_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from hojo_jp.text import FrontendUnavailableError, is_available
    from hojo_jp.text.mecari import MecariFrontend

    monkeypatch.setitem(sys.modules, "pymecari", None)  # import pymecari -> ImportError
    assert not is_available()
    with pytest.raises(FrontendUnavailableError, match="jp"):
        MecariFrontend()
