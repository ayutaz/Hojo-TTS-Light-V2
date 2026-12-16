"""Rewards (paper Eq. 5-12), t_end, group advantages and stop targets. Pure python."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hojo_jp.rl.asr import build_reward_asr
from hojo_jp.rl.rewards import (
    FRAME_RATE_HZ,
    CandidateReward,
    RewardConfig,
    candidate_reward,
    group_advantages,
    group_zscore,
    score_units,
    speech_end_seconds,
    stop_labels,
)

CFG = RewardConfig()
REF = "あいうえおかきくけこさしすせそたちつてと"  # 20 units


def _reward(hyp: str, **kw: object) -> CandidateReward:
    args: dict[str, object] = {
        "sim": 0.5,
        "duration_s": 3.0,
        "speech_end_s": 2.6,
        "asr_end_s": None,
        "stopped": True,
        "frames": 38,
        "cfg": CFG,
    }
    args.update(kw)
    return candidate_reward(REF, hyp, **args)  # type: ignore[arg-type]


def test_score_units_tail_counts() -> None:
    s = score_units("あいうえお", "あいうえお")
    assert (s.distance, s.i_tail, s.d_tail, s.body_distance) == (0, 0, 0, 0)
    s = score_units("あいうえお", "あいうえおかき")
    assert s.i_tail == 2 and s.body_distance == 0 and s.distance == 2
    s = score_units("あいうえお", "あいう")
    assert s.d_tail == 2 and s.prefix_distance == 0 and s.i_tail == 0
    s = score_units("あいうえお", "")
    assert s.d_tail == 5 and s.cer == 1.0


def test_cer_reward_eq5_clipped() -> None:
    assert _reward(REF).r_cer == 1.0
    r = _reward(REF[:-1] + "ん")
    assert r.cer == pytest.approx(1 / 20) and r.r_cer == pytest.approx(0.95)
    runaway = _reward(REF + "あ" * 40)
    assert runaway.cer > 1 and runaway.r_cer == 0.0


def test_insertion_penalty_eq9_gated_by_c() -> None:
    r = _reward(REF + "なに")
    assert r.c == 1 and r.i_tail == 2
    assert r.p_ins == pytest.approx(min(1.0, 2 / 20))
    assert r.v == 0 and r.p_over == 0.0  # V needs no tail insertion
    # body far from the reference -> C = 0 -> no insertion penalty
    garbled = _reward("かかかかかかかかかかかかかかかかかかかか" + "なに")
    assert garbled.c == 0 and garbled.p_ins == 0.0


def test_miss_penalty_eq9_window() -> None:
    r = _reward(REF[:-3])
    assert r.d_tail == 3
    assert r.p_miss == pytest.approx(3 / min(CFG.tail_window, 20))
    assert _reward(REF[:-12]).p_miss == 1.0
    short = candidate_reward(
        "あいう",
        "あ",
        sim=0.0,
        duration_s=1.0,
        speech_end_s=1.0,
        asr_end_s=None,
        stopped=True,
        frames=13,
        cfg=CFG,
    )
    assert short.p_miss == pytest.approx(2 / 3)  # min(K, N_x) = 3


def test_over_length_eq11() -> None:
    r = _reward(REF, duration_s=4.0, speech_end_s=2.0)
    assert r.v == 1
    assert r.p_over == pytest.approx((4.0 - 2.0 - CFG.grace_s) / 2.0)
    assert _reward(REF, duration_s=2.5, speech_end_s=2.0).p_over == 0.0
    assert _reward(REF, duration_s=30.0, speech_end_s=2.0).p_over == 1.0
    # t_end = min(asr word end, energy end)
    r = _reward(REF, duration_s=4.0, speech_end_s=3.0, asr_end_s=2.0)
    assert r.t_end == pytest.approx(2.0)


def test_end_reward_combines_terms() -> None:
    cfg = RewardConfig(lambda_ins=1.0, lambda_miss=2.0, lambda_over=0.5, lambda_nostop=0.25)
    r = candidate_reward(
        REF,
        REF[:-2],
        sim=0.0,
        duration_s=3.0,
        speech_end_s=2.8,
        asr_end_s=None,
        stopped=False,
        frames=38,
        cfg=cfg,
    )
    expected = -(1.0 * r.p_ins + 2.0 * r.p_miss + 0.5 * r.p_over + 0.25 * 1.0)
    assert r.p_nostop == 1.0 and r.r_end == pytest.approx(expected)


def test_stop_targets() -> None:
    ok = _reward(REF, duration_s=3.0, speech_end_s=2.6, frames=38)
    assert ok.stop_mode == "end" and ok.stop_frame == 38
    labels = stop_labels(ok)
    assert labels is not None and labels.sum() == 1 and labels[-1] == 1 and len(labels) == 38
    # ran past the end without stopping: stop t_end + stop_pad_s after the start
    late = _reward(REF, duration_s=6.0, speech_end_s=2.0, frames=75, stopped=False)
    assert late.stop_mode == "end"
    assert late.stop_frame == math.ceil((2.0 + CFG.stop_pad_s) * FRAME_RATE_HZ)
    # clean prefix that stopped too early: continue on every frame
    early = _reward(REF[:-4], frames=30)
    assert early.stop_mode == "early" and early.stop_frame == 30
    labels = stop_labels(early)
    assert labels is not None and labels.sum() == 0
    # garbage: no supervision
    assert _reward("かかかかかかか").stop_mode is None
    assert stop_labels(_reward("かかかかかかか")) is None


def test_speech_end_from_energy() -> None:
    sr = 24000
    t = np.arange(sr) / sr
    wav = np.concatenate([0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(sr)]).astype(np.float32)
    assert speech_end_seconds(wav, sr, CFG) == pytest.approx(1.0, abs=0.03)
    assert speech_end_seconds(np.zeros(sr, np.float32), sr, CFG) == 0.0


def test_group_zscore_floor_and_constant() -> None:
    assert np.allclose(group_zscore([0.3, 0.3, 0.3], std_floor=0.02), 0.0)
    z = group_zscore([0.0, 0.001], std_floor=0.02)
    assert np.allclose(z, [-0.025, 0.025])
    z = group_zscore([0.0, 1.0, 2.0, 3.0], std_floor=0.02)
    assert z.mean() == pytest.approx(0.0) and z.std() == pytest.approx(1.0)


def test_group_advantages_per_group() -> None:
    good, bad = _reward(REF), _reward(REF[:-10] + "かかかか")
    rs = [good, bad, good, good, good, good]
    adv = group_advantages(rs, [0, 0, 1, 1, 1, 1], CFG)
    assert adv.w[0] > 0 > adv.w[1]
    assert np.allclose(adv.w[2:], 0.0)  # identical candidates: no signal
    assert adv.zero_var_groups == 1
    clipped = group_advantages(rs, [0, 0, 1, 1, 1, 1], RewardConfig(adv_clip=0.5))
    assert np.abs(clipped.w).max() <= 0.5 + 1e-9
    only_cer = group_advantages(
        rs, [0, 0, 1, 1, 1, 1], RewardConfig(lambda_sim=0.0, lambda_end=0.0)
    )
    assert np.allclose(only_cer.w, only_cer.z_cer)


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(KeyError):
        RewardConfig.from_mapping({"lambda_wer": 1.0})
    assert RewardConfig.from_mapping({"grace_s": 1.0}).grace_s == 1.0


def test_reward_asr_refuses_eval_models() -> None:
    with pytest.raises(ValueError, match="evaluation model"):
        build_reward_asr({"backend": "faster_whisper", "model": "kotoba-whisper-v2.0"})
    with pytest.raises(ValueError):
        build_reward_asr({"backend": "hf_whisper", "model": "openai/whisper-large-v3"})
    asr = build_reward_asr(
        {"backend": "hf_whisper", "model": "openai/whisper-large-v3", "allow_eval_model": True}
    )
    assert asr.describe()["model"] == "openai/whisper-large-v3"  # lazy: nothing loaded
    default = build_reward_asr(None)
    assert default.describe()["model"] == "large-v3-turbo"
