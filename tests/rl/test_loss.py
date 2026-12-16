"""StopAwareGrowLoss: outputs, gradients, W2 anchor, advantage weighting, stop supervision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import hojo_jp.rl.loss as loss_mod
from hojo_jp.rl.asr import CallableRewardAsr
from hojo_jp.rl.loss import StopAwareGrowLoss
from hojo_jp.rl.model import load_init_weights
from hojo_jp.rl.rewards import Advantages

from .fakes import build_fake_policy, length_asr, make_prompt


def _batch(model: Any) -> dict[str, Any]:
    return {
        "prompts": [
            make_prompt(model, text="こんにちは", ref_frames=5, seed=1, max_frames=10),
            make_prompt(model, text="さようなら", ref_frames=8, seed=2, max_frames=12),
        ]
    }


def _loss(ref: Any, **kw: Any) -> StopAwareGrowLoss:
    args: dict[str, Any] = {
        "reference_model": ref,
        "rollout": {"group_size": 3},
        "asr": CallableRewardAsr(length_asr),
        "reading_converter": None,
    }
    args.update(kw)
    return StopAwareGrowLoss(**args)


def test_outputs_finite_and_gradients_reach_policy_only() -> None:
    torch.manual_seed(0)
    policy, ref = build_fake_policy(seed=0), build_fake_policy(seed=1)
    out = _loss(ref)(policy, _batch(policy))
    for key in ("total", "grow", "fm", "w2", "stop_sup", "cer", "sim", "r_end", "p_miss"):
        assert key in out and torch.isfinite(out[key]), key
    assert float(out["w2"]) > 0  # different weights -> different velocities
    assert float(out["candidates"]) == 6
    out["total"].backward()
    for name in ("lm.model.layers.0.self_attn.q_proj.weight", "audio_diffusion_head.net.0.weight"):
        grad = dict(policy.named_parameters())[name].grad
        assert grad is not None and float(grad.abs().sum()) > 0, name
    assert all(p.grad is None for p in ref.parameters())
    assert not any(p.requires_grad for p in ref.parameters())


def test_same_weights_zero_advantage_leaves_only_stop_term(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    policy, ref = build_fake_policy(seed=0), build_fake_policy(seed=0)

    def zero_adv(rewards: Any, group_ids: Any, cfg: Any) -> Advantages:
        z = np.zeros(len(rewards))
        return Advantages(w=z, z_cer=z, z_sim=z, z_end=z, zero_var_groups=2)

    monkeypatch.setattr(loss_mod, "group_advantages", zero_adv)
    out = _loss(ref)(policy, _batch(policy))
    assert float(out["grow"]) == 0.0
    assert float(out["w2"]) == pytest.approx(0.0, abs=1e-10)
    assert float(out["total"]) == pytest.approx(float(out["stop_sup"]), abs=1e-6)


def test_positive_advantage_moves_policy_towards_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """w = (+1, -1): after an SGD step the FM error of the + candidate drops relative to the -."""
    torch.manual_seed(0)
    policy = build_fake_policy(seed=0)

    def fixed(rewards: Any, group_ids: Any, cfg: Any) -> Advantages:
        w = np.asarray([1.0, -1.0] * (len(rewards) // 2))
        return Advantages(w=w, z_cer=w, z_sim=w, z_end=w, zero_var_groups=0)

    monkeypatch.setattr(loss_mod, "group_advantages", fixed)
    loss = StopAwareGrowLoss(
        reference_model=None,
        beta_w2=0.0,
        lambda_stop=0.0,
        rollout={"group_size": 2, "stop_threshold": 1.1},
        asr=CallableRewardAsr(length_asr),
        reading_converter=None,
    )
    batch = {"prompts": [make_prompt(policy, seed=3, max_frames=6)]}

    captured: dict[str, Any] = {}
    orig = loss_mod.run_teacher_forced

    def spy(model: Any, packed: Any, t: Any, noise: Any, k: int) -> Any:
        captured.update(packed=packed, t=t, noise=noise, k=k)
        return orig(model, packed, t, noise, k)

    monkeypatch.setattr(loss_mod, "run_teacher_forced", spy)
    torch.manual_seed(1)
    out = loss(policy, batch)

    def row_errors() -> torch.Tensor:
        with torch.no_grad():
            v, vt, _ = orig(policy, captured["packed"], captured["t"], captured["noise"], 4)
        err = ((v - vt) ** 2).mean(dim=(1, 2)).reshape(2, -1)
        return err.mean(1)

    before = row_errors()
    opt = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=0.05)
    out["total"].backward()
    opt.step()
    after = row_errors()
    assert float(after[0] - before[0]) < float(after[1] - before[1])


def test_stop_supervision_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    policy = build_fake_policy(seed=0)

    def full_text(wav: Any, sr: int, key: str) -> str:
        return "こんにちは"

    loss = _loss(None, beta_w2=0.0, asr=CallableRewardAsr(full_text))
    out = loss(policy, {"prompts": [make_prompt(policy, text="こんにちは", seed=4, max_frames=8)]})
    # every candidate transcribes the full sentence -> every candidate gets "end" labels
    assert float(out["stop_end"]) == 3
    assert float(out["stop_pos"]) == 3
    assert float(out["stop_frames"]) > 0 and float(out["stop_sup"]) > 0


def test_sim_reference_decoded_and_rollout_log(tmp_path: Path) -> None:
    torch.manual_seed(0)
    policy = build_fake_policy(seed=0)
    loss = _loss(
        None, beta_w2=0.0, sim_reference="decoded", log_dir=str(tmp_path), log_rollouts_every=1
    )
    out = loss(policy, _batch(policy))
    assert torch.isfinite(out["sim"])
    rows = (tmp_path / "rl_rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 6  # 2 prompts x G=3


def test_requires_reference_when_beta_positive() -> None:
    with pytest.raises(ValueError, match="reference_model"):
        StopAwareGrowLoss(reference_model=None, beta_w2=1.0)
    with pytest.raises(ValueError):
        StopAwareGrowLoss(reference_model=None, beta_w2=0.0, sim_reference="wav")


def test_load_init_weights(tmp_path: Path) -> None:
    src, dst = build_fake_policy(seed=0), build_fake_policy(seed=7)
    trainable = {k: v for k, v in src.state_dict().items() if not k.startswith("wav_encoder")}
    path = tmp_path / "step-00000010.pt"
    torch.save({"model": trainable, "step": 10}, path)
    report = load_init_weights(dst, path)
    assert report["loaded"] == len(trainable)
    for k, v in trainable.items():
        torch.testing.assert_close(dst.state_dict()[k], v, msg=k)
    torch.save({"model": {"nope.weight": torch.zeros(1)}}, tmp_path / "bad.pt")
    with pytest.raises(KeyError, match="not in the model"):
        load_init_weights(dst, tmp_path / "bad.pt")
    partial = {k: v for k, v in trainable.items() if not k.startswith("audio_diffusion_head")}
    torch.save({"model": partial}, tmp_path / "partial.pt")
    with pytest.raises(KeyError, match="audio_diffusion_head"):
        load_init_weights(dst, tmp_path / "partial.pt")


def test_neg_weight_cap_must_stay_below_beta() -> None:
    ref = build_fake_policy(seed=1)
    with pytest.raises(ValueError, match="neg_weight_cap"):
        _loss(ref, beta_w2=1.0, neg_weight_cap=1.0)
    with pytest.raises(ValueError, match="neg_weight_cap"):
        _loss(ref, beta_w2=1.0, lambda_grow=2.0, neg_weight_cap=0.5)
    with pytest.raises(ValueError, match="neg_weight_cap"):
        _loss(ref, neg_weight_cap=-0.1)
    _loss(ref, beta_w2=1.0, neg_weight_cap=0.5)


def test_neg_weight_cap_clips_only_negative_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """w = (+3, -3) -> (+3, -0.5): grow = mean(3 * FM_0 - 0.5 * FM_1)."""
    torch.manual_seed(0)
    policy, ref = build_fake_policy(seed=0), build_fake_policy(seed=1)

    def fixed(rewards: Any, group_ids: Any, cfg: Any) -> Advantages:
        w = np.asarray([3.0, -3.0] * (len(rewards) // 2))
        return Advantages(w=w, z_cer=w, z_sim=w, z_end=w, zero_var_groups=0)

    monkeypatch.setattr(loss_mod, "group_advantages", fixed)
    batch = {"prompts": [make_prompt(policy, seed=3, max_frames=6)]}
    kw = {"rollout": {"group_size": 2, "stop_threshold": 1.1}, "lambda_stop": 0.0}
    torch.manual_seed(1)
    capped = _loss(ref, neg_weight_cap=0.5, **kw)(policy, batch)
    torch.manual_seed(1)
    plain = _loss(ref, **kw)(policy, batch)
    # same rollout and noise -> same FM rows; only the negative weight differs
    assert float(capped["fm"]) == pytest.approx(float(plain["fm"]), rel=1e-5)
    assert float(capped["grow"]) > float(plain["grow"])
    assert float(capped["adv_abs"]) == pytest.approx(float(plain["adv_abs"]))
