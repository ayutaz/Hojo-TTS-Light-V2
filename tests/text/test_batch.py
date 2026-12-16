"""Tests of hojo_jp.text.batch (batch Mecari analysis -> pipeline text/ JSONL).

They run Mecari, so they skip like test_mecari.py when pymecari or the model is missing
(``PYMECARI_CACHE_DIR=<cache>`` on a Mac).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hojo_jp.text import Analysis, render_tagged
from hojo_jp.text.batch import OUTPUT_FIELDS, make_eval_set, run_batch

INPUT_ROWS: list[Any] = [
    {"uid": "u1", "sentence": "今日はいい天気ですね。", "alt": "今日はいい天気ですね。"},
    {"uid": "u2", "sentence": "ピアノを弾く。 ", "alt": "ピアノを弾く。"},  # alt differs
    {"uid": "u3", "sentence": "   "},  # empty_text
    {"uid": "u4", "sentence": "……！"},  # no_lexical_content
    {"uid": "u5"},  # missing_text
    {"sentence": "IDなし"},  # missing_id
    {"uid": "u1", "sentence": "重複です。"},  # duplicate_id
    {"uid": "u6", "sentence": "2026年12月16日に会いましょう!"},
]
OK_IDS = ["u1", "u2", "u6"]


def _write_input(path: Path, rows: list[Any], bad_line: bool = True) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    if bad_line:
        lines.insert(3, "{not json")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _run(inp: Path, out: Path, **kw: Any) -> Any:
    kw.setdefault("workers", 0)
    return run_batch(inp, out, id_field="uid", text_field="sentence", compare_fields=["alt"], **kw)


def test_output_format_and_failures(mecari: Any, tmp_path: Path) -> None:
    from hojo_jp.data.pipeline.text import reading_from_analysis_dict

    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    _write_input(inp, INPUT_ROWS)
    stats = _run(inp, out)

    rows = _read(out)
    assert [r["utterance_id"] for r in rows] == OK_IDS
    for r in rows:
        assert tuple(r)[: len(OUTPUT_FIELDS)] == OUTPUT_FIELDS
        a = Analysis.from_dict(r["analysis"])
        assert a.utt_id == r["utterance_id"]
        assert a.text == r["text_raw"]
        assert r["reading"] == reading_from_analysis_dict(r["analysis"])
        # training renders the analysis again: same text and frontend id
        again = render_tagged(a, r["style"])
        assert (again.text, again.frontend_id) == (r["text_rendered"], r["frontend_id"])
        assert r["frontend_id"].startswith("mecari-prons_pitch-D-r")
    by_id = {r["utterance_id"]: r for r in rows}
    assert "source_diff" not in by_id["u1"]
    assert by_id["u2"]["source_diff"] == {"alt": "ピアノを弾く。"}
    assert by_id["u1"]["text_rendered"] == "キョ'ーワ/イ'ー/テ'ンキデスネ。"

    fails = _read(tmp_path / "out.jsonl.failures.jsonl")
    reasons = {(f["utterance_id"], f["reason"]) for f in fails}
    assert reasons == {
        ("u3", "empty_text"),
        ("u4", "no_lexical_content"),
        ("u5", "missing_text"),
        ("line:4", "bad_json"),
        ("line:7", "missing_id"),
        ("u1", "duplicate_id"),
    }
    assert stats.n_ok == 3 and stats.n_failed == 6 and stats.n_source_diff == 1
    assert stats.as_dict()["n_input"] == len(INPUT_ROWS) + 1


def test_resume_skips_done_ids(mecari: Any, tmp_path: Path) -> None:
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    _write_input(inp, INPUT_ROWS[:2], bad_line=False)
    first = _run(inp, out)
    assert first.n_ok == 2
    with out.open("a", encoding="utf-8") as f:  # a run cut off in the middle of a line
        f.write('{"utterance_id": "u6", "text_raw": "20')

    _write_input(inp, INPUT_ROWS)
    second = _run(inp, out)
    assert second.n_skipped_done == 3  # u1, u2 and the duplicate u1
    assert second.n_ok == 1  # only u6
    rows = _read(out)
    assert [r["utterance_id"] for r in rows] == OK_IDS

    third = _run(inp, out)  # nothing left: successes and failures are both skipped
    assert third.n_ok == 0 and third.n_failed == 0
    assert _read(out) == rows


def test_pool_matches_in_process(mecari: Any, tmp_path: Path) -> None:
    inp = tmp_path / "in.jsonl"
    _write_input(inp, INPUT_ROWS)
    _run(inp, tmp_path / "a.jsonl", workers=0)
    _run(inp, tmp_path / "b.jsonl", workers=2, chunk_size=2)
    assert _read(tmp_path / "a.jsonl") == _read(tmp_path / "b.jsonl")
    assert _read(tmp_path / "a.jsonl.failures.jsonl") == _read(tmp_path / "b.jsonl.failures.jsonl")


def test_training_dataset_reads_output(mecari: Any, tmp_path: Path) -> None:
    datasets = pytest.importorskip("hojo_jp.train.datasets")
    inp = tmp_path / "in.jsonl"
    _write_input(inp, INPUT_ROWS)
    data_dir = tmp_path / "data"
    (data_dir / "manifest").mkdir(parents=True)
    _run(inp, data_dir / "text" / "shard-00000.jsonl", failures_path=tmp_path / "fail.jsonl")
    manifest = [{"utterance_id": u, "speaker_id": "s"} for u in OK_IDS]
    (data_dir / "manifest" / "shard-00000.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in manifest), encoding="utf-8"
    )
    text_rows = {r["utterance_id"]: r for r in _read(data_dir / "text" / "shard-00000.jsonl")}

    rows = datasets.load_pipeline_rows(data_dir)  # pipeline layout: joined by utterance_id
    assert [r["utterance_id"] for r in rows] == OK_IDS
    for row in rows:
        t = text_rows[row["utterance_id"]]
        assert row["reading"] == t["reading"]
        assert datasets.render_row(row, "D") == (t["text_rendered"], t["frontend_id"])
        # merged-manifest layout without analysis (no re-render): the stored rendering
        pre = {"text_rendered": t["text_rendered"], "frontend_id": t["frontend_id"]}
        assert datasets.render_row(pre, "D") == (t["text_rendered"], t["frontend_id"])


def test_eval_set(mecari: Any, tmp_path: Path) -> None:
    src = tmp_path / "set.json"
    src.write_text(
        json.dumps(
            {
                "name": "tiny",
                "version": "1",
                "description": "x",
                "meta": {"k": 1},
                "content_sha256": "abc",
                "n_items": 2,
                "items": [
                    {"id": "a", "text": "今日はいい天気ですね。", "category": "normal"},
                    {"id": "b", "text": "……"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    for style, expected in (
        ("D", "キョ'ーワ/イ'ー/テ'ンキデスネ。"),
        ("C", "キョーワイーテンキデスネ。"),
    ):
        dst = tmp_path / f"set_{style}.json"
        make_eval_set(src, dst, style=style)
        data = json.loads(dst.read_text(encoding="utf-8"))
        assert data["name"] == f"tiny_{style}"
        assert data["n_items"] == 1 and data["meta"]["dropped"] == ["b"]
        assert data["content_sha256"] is None and data["meta"]["k"] == 1
        (item,) = data["items"]
        # text stays the scored sentence; the model input goes to synth_text (EvalItem)
        assert item["synth_text"] == expected
        assert item["text"] == "今日はいい天気ですね。"
        assert item["category"] == "normal"
        assert item["meta"]["frontend_id"] == data["meta"]["frontend_id"]
        assert item["meta"]["frontend_id"].startswith(f"mecari-prons_pitch-{style}-r")
        from hojo_jp.eval.manifest import load_eval_set

        assert load_eval_set(dst).items[0].synth_text == expected
