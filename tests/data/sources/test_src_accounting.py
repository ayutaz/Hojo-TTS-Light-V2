"""Index-vs-extracted reconciliation (guards against silently skipped members)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hojo_jp.data.sources.accounting import IncompleteShardError, ShardAccounting


def test_complete_shard_passes(tmp_path: Path) -> None:
    acc = ShardAccounting("gol", "A.tar")
    for _ in range(10):
        acc.expect(2.0)
        acc.extracted(2.0)
    report = acc.finalize(report_path=tmp_path / "r.jsonl")
    assert report.ok and report.warnings == []
    row = json.loads((tmp_path / "r.jsonl").read_text().splitlines()[0])
    assert row["expected_count"] == 10 and row["extracted_count"] == 10


def test_missing_members_over_threshold_fail(tmp_path: Path) -> None:
    acc = ShardAccounting("gol", "A.tar")
    for i in range(10):
        acc.expect(2.0)
        if i < 7:
            acc.extracted(2.0)
        else:
            acc.miss("member_not_in_tar", 2.0, detail=f"x{i}.wav")
    with pytest.raises(IncompleteShardError) as info:
        acc.finalize(report_path=tmp_path / "r.jsonl", max_missing_ratio=0.05)
    assert "member_not_in_tar" in str(info.value)
    # The failing report is still written.
    row = json.loads((tmp_path / "r.jsonl").read_text().splitlines()[0])
    assert row["ok"] is False and row["missing"]["member_not_in_tar"] == 3


def test_small_missing_ratio_warns_only() -> None:
    acc = ShardAccounting("moe", "x.zip")
    for i in range(100):
        acc.expect(1.0)
        if i == 0:
            acc.miss("decode_error", 1.0)
        else:
            acc.extracted(1.0)
    report = acc.finalize(max_missing_ratio=0.05)
    assert report.ok
    assert any("decode_error" in w for w in report.warnings)


def test_unaccounted_gap_is_detected() -> None:
    # Expected 10, only 4 extracted and nobody called miss(): a silent skip.
    acc = ShardAccounting("gol", "A_part1.tar")
    for i in range(10):
        acc.expect(1.0)
        if i < 4:
            acc.extracted(1.0)
    with pytest.raises(IncompleteShardError) as info:
        acc.finalize(max_missing_ratio=0.05)
    assert "unaccounted" in str(info.value)


def test_duration_mismatch_warns() -> None:
    acc = ShardAccounting("gol", "A.tar")
    acc.expect(10.0)
    acc.extracted(7.0)
    report = acc.finalize(max_missing_ratio=0.05, duration_tolerance=0.02)
    assert any("seconds" in w for w in report.warnings)


def test_partial_pass_skips_completeness_check() -> None:
    acc = ShardAccounting("gol", "A.tar")
    for _ in range(10):
        acc.expect(1.0)
    acc.extracted(1.0)
    report = acc.finalize(partial=True)
    assert report.ok and report.partial
