"""Failure detectors and statistics (bootstrap CI, paired comparison, truncation)."""

from __future__ import annotations

import pytest

from hojo_jp.eval.failures import FailureThresholds, detect_failures, longest_repeat
from hojo_jp.eval.stats import (
    bootstrap_mean_ci,
    paired_compare,
    percentile_cutetts,
    required_n,
    summarize_rows,
)

# --- failures ---------------------------------------------------------------------------


def test_truncated_end_detected_from_trailing_deletions() -> None:
    f = detect_failures("今日はとても良い天気ですね", "今日はとても良い")
    assert "truncated_end" in f.flags
    assert f.tail_deleted == 5
    assert "extra_tail" not in f.flags


def test_extra_tail_detected_from_trailing_insertions() -> None:
    f = detect_failures("今日は良い天気です", "今日は良い天気ですあのそれでですね")
    assert "extra_tail" in f.flags
    assert f.tail_inserted >= 5


def test_clean_hypothesis_has_no_flags() -> None:
    assert detect_failures("今日は良い天気です", "今日は良い天気です").flags == ()


def test_repetition_detected() -> None:
    f = detect_failures("ありがとう", "ありがとうありがとうありがとうありがとう")
    assert "repetition" in f.flags
    assert longest_repeat("ああああああ") == ("あ", 6)
    assert longest_repeat("abcabcabcx")[1] == 3
    # repetitions already in the reference are not flagged
    assert "repetition" not in detect_failures("はははははは", "はははははは").flags


def test_runaway_insertion_ratio() -> None:
    f = detect_failures("はい", "はいそうですねそれではまた明日")
    assert "runaway" in f.flags


def test_secondary_asr_disagreement() -> None:
    f = detect_failures(
        "今日は良い天気です", "今日は良い天気です", secondary="全然違う文章が出てきた"
    )
    assert "asr_disagreement" in f.flags
    assert f.asr_disagreement_cer is not None and f.asr_disagreement_cer > 0.3


def test_signal_based_flags() -> None:
    stats = {
        "duration_s": 12.0,
        "is_silent": False,
        "has_nonfinite": False,
        "leading_silence_s": 0.1,
        "trailing_silence_s": 3.0,
        "longest_pause_s": 2.5,
    }
    f = detect_failures("あ", "あ", signal=stats, max_duration_s=12.0)
    assert {"hit_max_length", "long_trailing_silence", "long_pause"} <= set(f.flags)
    silent = detect_failures("あ", "", signal={"duration_s": 1.0, "is_silent": True})
    assert "silent" in silent.flags
    assert "empty_transcript" in silent.flags


def test_generation_error_flag() -> None:
    f = detect_failures("あ", None, error="RuntimeError: boom")
    assert f.flags == ("generation_failed",)


def test_thresholds_are_configurable() -> None:
    th = FailureThresholds(tail_min_chars=10)
    assert (
        "truncated_end"
        not in detect_failures(
            "今日はとても良い天気ですね", "今日はとても良い", thresholds=th
        ).flags
    )


# --- stats ------------------------------------------------------------------------------


def test_bootstrap_ci_contains_mean_and_is_deterministic() -> None:
    values = [0.1, 0.2, 0.0, 0.5, 0.3, 0.1, 0.2]
    lo, hi = bootstrap_mean_ci(values, seed=1)
    assert lo <= sum(values) / len(values) <= hi
    assert (lo, hi) == bootstrap_mean_ci(values, seed=1)
    assert bootstrap_mean_ci([0.3]) == (0.3, 0.3)


def test_paired_compare_sign_and_significance() -> None:
    a = [0.30, 0.25, 0.40, 0.35, 0.20, 0.30, 0.28, 0.33]
    b = [x - 0.1 for x in a]
    cmp = paired_compare(a, b, resamples=2000)
    assert cmp.difference == pytest.approx(-0.1)
    assert cmp.significant and cmp.better == len(a)
    with pytest.raises(ValueError):
        paired_compare([0.1], [0.2, 0.3])


def test_required_n() -> None:
    assert required_n(0.13, 0.02) == 332


def test_percentile_cutetts_definition() -> None:
    values = [float(i) for i in range(1, 11)]
    assert percentile_cutetts(values, 0.9) == 9.0  # ordered[int(n*0.9)-1]
    assert percentile_cutetts(values[:5], 0.9) is None


def test_summarize_rows_separates_failed_and_truncated() -> None:
    rows = [
        {"status": "ok", "cer": 0.1, "cer_reading": 0.05, "ref_len": 10, "flags": []},
        {"status": "ok", "cer": 0.3, "cer_reading": 0.1, "ref_len": 10, "flags": []},
        {
            "status": "ok",
            "cer": 0.9,
            "cer_reading": 0.8,
            "ref_len": 20,
            "flags": ["hit_max_length"],
        },
        {"status": "error", "flags": ["generation_failed"]},
    ]
    s = summarize_rows(rows, metrics=("cer", "cer_reading"))
    assert s["n_rows"] == 4 and s["n_ok"] == 3 and s["n_failed"] == 1
    assert s["cer"]["mean"] == pytest.approx((0.1 + 0.3 + 0.9) / 3)
    assert s["cer"]["micro"] == pytest.approx((1 + 3 + 18) / 40)
    assert s["cer"]["mean_excl_truncated"] == pytest.approx(0.2)
    assert s["cer"]["ci95"][0] <= s["cer"]["mean"] <= s["cer"]["ci95"][1]
    assert s["n_truncated"] == 1
    assert s["flags"]["hit_max_length"] == 1 and s["flags"]["generation_failed"] == 1
