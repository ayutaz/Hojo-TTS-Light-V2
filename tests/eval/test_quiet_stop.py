"""無音による打ち切り（hojo_jp.eval.quiet_stop）。"""

from __future__ import annotations

import numpy as np
import pytest

from hojo_jp.eval.quiet_stop import QuietStopConfig, frame_db, make_quiet_stop_config, quiet_stop

N = 1920  # 80 ms at 24 kHz


def loud(amp: float = 0.1) -> np.ndarray:
    return np.full(N, amp, dtype=np.float32)


def soft(amp: float = 1e-3) -> np.ndarray:  # 40 dB below loud()
    return np.full(N, amp, dtype=np.float32)


def run(frames, cfg=None):
    metrics: dict = {}
    out = list(quiet_stop(iter(frames), cfg or QuietStopConfig(), metrics))
    return out, metrics


def test_frame_db() -> None:
    assert frame_db(loud(0.1)) == pytest.approx(-20.0)
    assert frame_db(np.zeros(N)) == float("-inf")
    assert frame_db(np.zeros(0)) == float("-inf")


def test_passes_through_when_upstream_stops() -> None:
    frames = [loud()] * 8 + [soft()] * 4
    out, m = run(frames)
    assert len(out) == len(frames)
    assert m["quiet_stop"] == 0 and "stop_reason" not in m


def test_stops_after_a_long_quiet_run_and_keeps_the_head() -> None:
    cfg = QuietStopConfig(frames=5, keep_frames=2)
    frames = [loud()] * 8 + [soft()] * 30
    out, m = run(frames, cfg)
    assert len(out) == 8 + 2
    assert m["quiet_stop"] == 1
    assert m["stop_reason"] == "quiet_stop_13"
    assert m["frames"] == 10


def test_a_pause_inside_speech_is_kept() -> None:
    cfg = QuietStopConfig(frames=5, keep_frames=1)
    frames = [loud()] * 6 + [soft()] * 4 + [loud()] * 6
    out, m = run(frames, cfg)
    assert len(out) == len(frames)
    assert all(a is b for a, b in zip(out, frames, strict=True))  # order kept
    assert m["quiet_stop"] == 0


def test_quiet_before_speech_is_not_cut() -> None:
    cfg = QuietStopConfig(frames=3, min_speech_frames=2)
    frames = [soft()] * 10 + [loud()] * 4
    out, m = run(frames, cfg)
    assert len(out) == len(frames)
    assert m["quiet_stop"] == 0


def test_floor_db_catches_quiet_speakers() -> None:
    # all frames are soft (-60 dBFS); relative to the peak nothing is quiet, but the floor is
    cfg = QuietStopConfig(frames=3, keep_frames=0, floor_db=-50.0, min_speech_frames=1)
    frames = [loud()] * 2 + [soft()] * 10
    out, m = run(frames, cfg)
    assert len(out) == 2 and m["quiet_stop"] == 1


def test_closes_the_upstream_generator() -> None:
    closed = []

    def gen():
        try:
            yield from [loud()] * 6
            while True:
                yield soft()
        finally:
            closed.append(True)

    metrics: dict = {}
    out = list(quiet_stop(gen(), QuietStopConfig(frames=4, keep_frames=0), metrics))
    assert len(out) == 6 and closed == [True]


def test_make_config() -> None:
    assert make_quiet_stop_config(None) is None
    assert make_quiet_stop_config(False) is None
    assert make_quiet_stop_config(True) == QuietStopConfig()
    assert make_quiet_stop_config({"frames": 6}).frames == 6
    with pytest.raises(TypeError):
        make_quiet_stop_config("yes")
    with pytest.raises(ValueError):
        QuietStopConfig(frames=2, keep_frames=3)
    assert QuietStopConfig().describe()["quiet_stop_frames"] == 10
