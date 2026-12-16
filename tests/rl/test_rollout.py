"""Rollout shapes, stopping rules, batching and teacher-forced consistency (tiny real Qwen3)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from hojo_jp.rl.forward import pack_candidates, teacher_forced
from hojo_jp.rl.rollout import RolloutConfig, eval_mode, generate_groups
from hojo_jp.train.packing import pack_example, prompt_spec_from_tokenizer, text_segment_ids

from .fakes import LATENT, FakeHead, build_fake_policy, make_prompt


def _prompts(model: Any) -> list[dict[str, Any]]:
    return [
        make_prompt(model, text="こんにちは", ref_frames=5, seed=1, max_frames=9),
        make_prompt(model, text="ありがとうございました", ref_frames=11, seed=2, max_frames=14),
        make_prompt(model, text="はい", ref_frames=3, seed=3, max_frames=6),
    ]


def test_group_shapes_and_reasons() -> None:
    torch.manual_seed(0)
    model = build_fake_policy()
    prompts = _prompts(model)
    cands, stats = generate_groups(model, prompts, RolloutConfig(group_size=4))
    assert len(cands) == 12
    assert [c.prompt for c in cands] == [0] * 4 + [1] * 4 + [2] * 4
    for c in cands:
        n = c.frames
        assert c.latents.shape == (n, LATENT) and c.latents.dtype == torch.float32
        assert c.stop_probs.shape == (n,)
        assert 1 <= n <= prompts[c.prompt]["max_frames"]
        if c.stopped:
            assert c.stop_reason.startswith(f"stop_at_{n}_")
            assert float(c.stop_probs[-1]) >= 0.3
            assert bool((c.stop_probs[:-1] < 0.3).all())
        else:
            assert c.stop_reason.startswith(f"budget_{n}_")
            assert n == prompts[c.prompt]["max_frames"]
    assert 0.0 <= stats["stop_fail_rate"] <= 1.0
    # candidates of one prompt differ (DiT noise)
    assert not torch.equal(cands[0].latents[:1], cands[1].latents[:1])


def test_budget_and_max_seq_len() -> None:
    torch.manual_seed(0)
    model = build_fake_policy()
    prompts = _prompts(model)
    cands, stats = generate_groups(model, prompts, RolloutConfig(group_size=2, stop_threshold=1.1))
    assert stats["stop_fail_rate"] == 1.0
    assert [c.frames for c in cands] == [9, 9, 14, 14, 6, 6]
    small = build_fake_policy(max_seq_len=int(prompts[1]["prefix_len"]) + 5)
    cands, _ = generate_groups(small, [prompts[1]], RolloutConfig(group_size=2, stop_threshold=1.1))
    for c in cands:
        assert c.stop_reason == "max_seq_len"
        assert prompts[1]["prefix_len"] + c.frames == small.max_seq_len


def _deterministic_head(monkeypatch: pytest.MonkeyPatch) -> None:
    original = FakeHead.sample

    def sample(self: FakeHead, z: torch.Tensor, cfg: float, num_sampling_steps: int, **kw: Any):
        kw["initial_x"] = torch.zeros(z.shape[0], LATENT, device=z.device)
        return original(self, z, cfg, num_sampling_steps, **kw)

    monkeypatch.setattr(FakeHead, "sample", sample)


def test_batched_prompts_match_unbatched(monkeypatch: pytest.MonkeyPatch) -> None:
    """Left padding + explicit positions give the same frames as one prompt at a time."""
    _deterministic_head(monkeypatch)
    model = build_fake_policy()
    prompts = _prompts(model)
    cfg = RolloutConfig(group_size=2, stop_threshold=1.1)
    batched, _ = generate_groups(model, prompts, cfg)
    single, _ = generate_groups(
        model, prompts, RolloutConfig(group_size=2, stop_threshold=1.1, batch_prompts=False)
    )
    for a, b in zip(batched, single, strict=True):
        assert a.frames == b.frames
        torch.testing.assert_close(a.latents, b.latents, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(a.stop_probs, b.stop_probs, atol=2e-5, rtol=1e-4)


def test_teacher_forced_reproduces_rollout() -> None:
    """Packing the generated frames back gives the rollout's hidden states (same P(stop))."""
    torch.manual_seed(0)
    model = build_fake_policy()
    prompts = _prompts(model)
    cands, _ = generate_groups(model, prompts, RolloutConfig(group_size=2, stop_threshold=0.9))
    packed = pack_candidates(
        prompts, [c.prompt for c in cands], [c.latents for c in cands], torch.device("cpu")
    )
    m = int(packed.frames.sum())
    t = torch.rand(m)
    noise = torch.randn(m, 1, LATENT)
    with eval_mode(model), torch.no_grad():
        v_pred, v_target, stop_logits = teacher_forced(model, packed.tensors, t, noise, 1)
    probs = F.softmax(stop_logits, dim=-1)[:, 1]
    torch.testing.assert_close(
        probs, torch.cat([c.stop_probs for c in cands]), atol=2e-5, rtol=1e-4
    )
    assert v_pred.shape == v_target.shape == (m, 1, LATENT)
    # x1 of the FM target is the scaled generated frame: v* + noise
    x1 = model._scale_acoustic_latents(torch.cat([c.latents for c in cands]))
    torch.testing.assert_close((v_target + noise).squeeze(1), x1, atol=1e-5, rtol=1e-5)


def test_pack_candidates_equals_pack_example() -> None:
    torch.manual_seed(0)
    model = build_fake_policy()
    spec = prompt_spec_from_tokenizer(model.tokenizer)
    prompt = make_prompt(model, text="テスト", ref_frames=4, seed=5)
    lat = torch.randn(7, LATENT)
    got = pack_candidates([prompt], [0], [lat], torch.device("cpu")).tensors
    ids = text_segment_ids(model.tokenizer, spec, "テスト")
    want = pack_example(spec, ids, lat, prompt["ref_latents"], prompt["speaker"], model.max_seq_len)
    for key in (
        "input_text_ids",
        "input_audio_bits",
        "speech_mask",
        "speaker_linear_mask",
        "attention_mask",
        "audio_labels",
        "audio_loss_mask",
    ):
        torch.testing.assert_close(got[key][0], want[key], msg=key)
    assert int(got["audio_loss_mask"].sum()) == 7


def test_rollout_restores_modes_and_sampler() -> None:
    model = build_fake_policy()
    model.train()
    model.wav_encoder.eval()
    generate_groups(model, _prompts(model)[:1], RolloutConfig(group_size=2))
    assert model.training and model.lm.training and not model.wav_encoder.training
    assert "sample" not in model.audio_diffusion_head.__dict__


def test_rollout_config_validation() -> None:
    with pytest.raises(ValueError):
        RolloutConfig.from_mapping({"group_size": 1})
    with pytest.raises(KeyError):
        RolloutConfig.from_mapping({"temperature": 1.0})
