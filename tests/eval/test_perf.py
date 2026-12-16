"""Tests for hojo_jp.eval.perf (RTF / First Audio Latency / peak memory harness)."""

from __future__ import annotations

import json
import textwrap
import time
from collections.abc import Iterator

import numpy as np
import pytest

from hojo_jp.eval.perf import (
    PerfRecord,
    PerfReport,
    PerfSummary,
    long_text_memory,
    measure,
    summarize,
)

SR = 1000


class CountingSynth:
    """1 sample per character at 1 kHz -> audio_s = n_chars / 1000."""

    sample_rate = SR

    def __init__(self, delay_s: float = 0.0, fail_on: str | None = None) -> None:
        self.calls: list[str] = []
        self.kwargs: list[dict[str, object]] = []
        self.delay_s = delay_s
        self.fail_on = fail_on

    def __call__(
        self,
        text: str,
        *,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        self.calls.append(text)
        self.kwargs.append({"reference_audio": reference_audio, "seed": seed})
        if self.fail_on is not None and self.fail_on in text:
            raise RuntimeError(f"boom on {text}")
        if self.delay_s:
            time.sleep(self.delay_s)
        return np.zeros(len(text), dtype=np.float32)


class StreamingSynth:
    sample_rate = SR

    def __init__(self, first_delay_s: float, rest_delay_s: float, n_chunks: int = 3) -> None:
        self.first_delay_s = first_delay_s
        self.rest_delay_s = rest_delay_s
        self.n_chunks = n_chunks

    def __call__(self, text: str, **_: object) -> Iterator[np.ndarray]:
        def gen() -> Iterator[np.ndarray]:
            time.sleep(self.first_delay_s)
            yield np.zeros(100, dtype=np.float32)
            for _ in range(self.n_chunks - 1):
                time.sleep(self.rest_delay_s)
                yield np.zeros(100, dtype=np.float32)

        return gen()


def test_measure_records_every_text_times_repeats_and_excludes_warmup() -> None:
    synth = CountingSynth()
    report = measure(synth, ["aa", "bbbb"], warmup=2, repeats=3, track_memory=False)
    assert isinstance(report, PerfReport)
    assert len(synth.calls) == 2 + 2 * 3
    assert len(report.records) == 6
    assert [r.text for r in report.records] == ["aa", "bbbb"] * 3
    assert report.summary.n == 6
    assert report.summary.n_failed == 0


def test_measure_passes_reference_audio_and_seed_to_the_synthesizer() -> None:
    synth = CountingSynth()
    measure(synth, ["a"], warmup=0, reference_audio="ref.wav", seed=7, track_memory=False)
    assert synth.kwargs == [{"reference_audio": "ref.wav", "seed": 7}]


def test_non_streaming_record_fields() -> None:
    synth = CountingSynth(delay_s=0.02)
    report = measure(synth, ["x" * 50], warmup=0, track_memory=False)
    (rec,) = report.records
    assert isinstance(rec, PerfRecord)
    assert rec.n_chars == 50
    assert rec.audio_s == pytest.approx(0.05)
    assert rec.wall_s >= 0.02
    assert rec.rtf == pytest.approx(rec.wall_s / rec.audio_s)
    # Non-streaming: the first audio arrives with the whole utterance.
    assert rec.first_audio_s == pytest.approx(rec.wall_s)
    assert rec.error is None
    assert rec.peak_rss_mb is None
    assert rec.peak_vram_mb is None


def test_streaming_first_audio_latency_is_time_to_first_chunk() -> None:
    synth = StreamingSynth(first_delay_s=0.02, rest_delay_s=0.05, n_chunks=3)
    report = measure(synth, ["hello"], warmup=0, track_memory=False)
    (rec,) = report.records
    assert rec.audio_s == pytest.approx(0.3)
    assert 0.02 <= rec.first_audio_s < 0.07
    assert rec.wall_s >= 0.12
    assert rec.first_audio_s < rec.wall_s


def test_exceptions_are_recorded_and_measurement_continues() -> None:
    synth = CountingSynth(fail_on="bad")
    report = measure(synth, ["ok1", "bad", "ok2"], warmup=0, track_memory=False)
    assert [r.text for r in report.records] == ["ok1", "bad", "ok2"]
    bad = report.records[1]
    assert bad.error is not None and "boom on bad" in bad.error
    assert bad.rtf is None and bad.first_audio_s is None
    assert report.summary.n_failed == 1
    assert report.summary.n == 3


def test_warmup_failures_do_not_abort_or_count() -> None:
    synth = CountingSynth(fail_on="bad")
    report = measure(synth, ["bad", "ok"], warmup=1, track_memory=False)
    assert len(report.records) == 2
    assert report.summary.n_failed == 1


def test_track_memory_reports_peak_rss() -> None:
    report = measure(CountingSynth(), ["abc"], warmup=0, track_memory=True, device="cpu")
    (rec,) = report.records
    assert rec.peak_rss_mb is not None and rec.peak_rss_mb > 0
    assert rec.peak_vram_mb is None
    assert report.summary.peak_rss_mb == pytest.approx(rec.peak_rss_mb)
    assert report.summary.peak_vram_mb is None


def test_background_sampler_catches_a_transient_allocation() -> None:
    """Run in a fresh interpreter: inside the full suite the process already holds ~10 GB of
    freed-but-resident memory, so a new 128 MiB block does not raise RSS at all."""
    import subprocess
    import sys

    code = textwrap.dedent(
        """
        import json, time
        import numpy as np, psutil
        from hojo_jp.eval.perf import measure

        class AllocatingSynth:
            sample_rate = 16000

            def __call__(self, text, **_):
                block = np.random.default_rng(0).random(128 * 1024 * 1024 // 8)
                time.sleep(0.1)
                block[0] = 2.0
                del block
                return np.zeros(len(text), dtype=np.float32)

        baseline = psutil.Process().memory_info().rss / 2**20
        report = measure(AllocatingSynth(), ["abc"], warmup=0, track_memory=True,
                         device="cpu", sample_interval_s=0.005)
        print(json.dumps({"baseline": baseline, "peak": report.records[0].peak_rss_mb}))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["peak"] is not None
    assert res["peak"] >= res["baseline"] + 40


def test_summarize_uses_linear_percentiles() -> None:
    recs = [
        PerfRecord(
            text="t",
            n_chars=1,
            audio_s=1.0,
            wall_s=float(v),
            rtf=float(v),
            first_audio_s=float(v) / 10,
            peak_rss_mb=100.0 + v,
            peak_vram_mb=None,
            error=None,
        )
        for v in (1, 2, 3, 4)
    ]
    s = summarize(recs)
    assert isinstance(s, PerfSummary)
    assert s.rtf_mean == pytest.approx(2.5)
    assert s.rtf_p50 == pytest.approx(2.5)
    assert s.rtf_p95 == pytest.approx(float(np.percentile([1, 2, 3, 4], 95)))
    assert s.fal_p50 == pytest.approx(0.25)
    assert s.fal_p99 == pytest.approx(float(np.percentile([0.1, 0.2, 0.3, 0.4], 99)))
    assert s.peak_rss_mb == pytest.approx(104.0)
    assert s.peak_vram_mb is None
    # Overall RTF = total wall / total audio (paper's definition).
    assert s.rtf_overall == pytest.approx(10.0 / 4.0)


def test_summarize_single_and_empty() -> None:
    one = PerfRecord("t", 1, 1.0, 0.5, 0.5, 0.5, None, None, None)
    s = summarize([one])
    assert s.rtf_p50 == pytest.approx(0.5) and s.fal_p99 == pytest.approx(0.5)
    empty = summarize([])
    assert empty.n == 0 and empty.rtf_mean is None and empty.fal_p95 is None


def test_all_failed_summary_has_none_statistics() -> None:
    report = measure(CountingSynth(fail_on="x"), ["x1", "x2"], warmup=0, track_memory=False)
    assert report.summary.n_failed == 2
    assert report.summary.rtf_mean is None
    assert report.summary.fal_p50 is None


def test_zero_length_audio_gives_none_rtf() -> None:
    report = measure(CountingSynth(), [""], warmup=0, track_memory=False)
    (rec,) = report.records
    assert rec.audio_s == 0.0
    assert rec.rtf is None


def test_to_dict_is_strict_json() -> None:
    synth = CountingSynth(fail_on="bad")
    report = measure(synth, ["ok", "bad", ""], warmup=1, track_memory=True, device="cpu")
    data = report.to_dict()
    text = json.dumps(data, allow_nan=False, ensure_ascii=False)
    back = json.loads(text)
    assert set(back) >= {"records", "summary", "config"}
    assert len(back["records"]) == 3
    assert back["summary"]["n_failed"] == 1
    assert back["config"]["warmup"] == 1


def test_long_text_memory_grows_text_to_each_length() -> None:
    synth = CountingSynth()
    recs = long_text_memory(synth, "あいう。", lengths=(5, 10, 20), track_memory=True, device="cpu")
    assert [r.n_chars for r in recs] == [5, 10, 20]
    assert recs[0].text == "あいう。あ"
    assert all(r.peak_rss_mb is not None for r in recs)
    assert all(r.error is None for r in recs)


def test_long_text_memory_rejects_empty_base_text() -> None:
    with pytest.raises(ValueError):
        long_text_memory(CountingSynth(), "   ", lengths=(5,))


class MetricsSynth(CountingSynth):
    """Exposes upstream-style per-call metrics like the Hojo adapters."""

    def __call__(self, text: str, **kwargs: object) -> np.ndarray:  # type: ignore[override]
        self.last_metrics = {"first_pcm_seconds": 0.01 * len(text), "stop_reason": "stop"}
        return super().__call__(text, **kwargs)  # type: ignore[arg-type]


def test_adapter_last_metrics_are_copied_into_extra() -> None:
    report = measure(MetricsSynth(), ["ab", "abcd"], warmup=0, track_memory=False)
    assert [r.extra for r in report.records] == [
        {"first_pcm_seconds": 0.02, "stop_reason": "stop"},
        {"first_pcm_seconds": 0.04, "stop_reason": "stop"},
    ]
    json.dumps(report.to_dict(), allow_nan=False)


def test_extra_is_none_without_last_metrics() -> None:
    report = measure(CountingSynth(), ["ab"], warmup=0, track_memory=False)
    assert report.records[0].extra is None
