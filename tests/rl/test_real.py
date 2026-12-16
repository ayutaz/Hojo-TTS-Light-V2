"""Real weights on CPU (slow; skipped when the HF package is not downloaded).

* the prompt layout equals the upstream ``_build_voice_clone_prefix``;
* with the DiT noise fixed, the rollout reproduces ``generate_voice_clone`` frame by frame
  (the evaluation's closed-loop AR);
* one Stop-Aware GROW loss call with the real model is finite and reaches every trainable group.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from hojo_jp.rl.asr import CallableRewardAsr
from hojo_jp.rl.loss import StopAwareGrowLoss
from hojo_jp.rl.rollout import RolloutConfig, generate_groups
from hojo_jp.train.packing import pack_example, prompt_spec_from_tokenizer, text_segment_ids
from hojo_jp.train.tts_eval import bind_inference_sampling

from ..train.test_hojo_real import _find

pytestmark = pytest.mark.slow
TEXT = "今日はいい天気ですね。"


@pytest.fixture(scope="module")
def real(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    pkg = _find("config.json", "cuda/llm/model.safetensors", "cuda/dit/model.safetensors")
    if pkg is None:
        pytest.skip("Hojo HF package not found (set HOJO_TTS_HF_DIR)")
    import soundfile as sf

    from hojo_jp.rl.model import build_policy_model, freeze_reference

    work = tmp_path_factory.mktemp("real")
    torch.manual_seed(0)
    model = build_policy_model(None, hf_dir=str(pkg), work_dir=str(work))
    wav = (torch.randn(1, 72000) * 0.05).float()
    path = work / "ref.wav"
    sf.write(path, wav[0].numpy(), 24000)
    return {
        "model": model,
        "pkg": pkg,
        "work": work,
        "ref_wav": path,
        "ref": lambda: freeze_reference(
            build_policy_model(None, hf_dir=str(pkg), work_dir=str(work))
        ),
    }


def _prompt(model: Any, ref_wav: Path, max_frames: int) -> dict[str, Any]:
    import utils.infer_qwtts_rvq as off

    spec = prompt_spec_from_tokenizer(model.tokenizer)
    w, n = off._load_reference_wav(str(ref_wav))
    lat = model._encode_wav_batch(w, n)[0]
    spk = model._encode_speaker_embeddings(w, n)[0].float()
    p = pack_example(
        spec,
        text_segment_ids(model.tokenizer, spec, TEXT),
        torch.zeros(1, 64),
        lat,
        spk,
        model.max_seq_len,
    )
    return {
        "prefix_ids": p["input_text_ids"],
        "prefix_bits": p["input_audio_bits"],
        "prefix_speech": p["speech_mask"],
        "prefix_spk": p["speaker_linear_mask"],
        "speaker": p["speaker_embeddings"],
        "ref_latents": lat,
        "prefix_len": int(p["input_text_ids"].shape[0]),
        "gt_frames": max_frames,
        "max_frames": max_frames,
        "audio_pad_token_id": spec.audio_pad_token_id,
        "pad_token_id": spec.pad_token_id,
        "uid": "real",
        "reward_text": TEXT,
    }


def test_prefix_matches_upstream(real: dict[str, Any]) -> None:
    import utils.infer_qwtts_rvq as off

    model = real["model"]
    w, n = off._load_reference_wav(str(real["ref_wav"]))
    with torch.no_grad():
        up = off._build_voice_clone_prefix(model, TEXT, w, n)
        prompt = _prompt(model, real["ref_wav"], 10)
    assert torch.equal(up["input_text_ids"][0], prompt["prefix_ids"])
    assert torch.equal(up["speech_mask"][0], prompt["prefix_speech"])
    assert torch.equal(up["speaker_linear_mask"][0], prompt["prefix_spk"])
    torch.testing.assert_close(up["input_audio_bits"][0], prompt["prefix_bits"])


def test_rollout_matches_generate_voice_clone(
    real: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import utils.infer_qwtts_rvq as off

    model = real["model"].eval()
    head_cls = type(model.audio_diffusion_head)
    original = head_cls.sample

    def fixed_noise(self: Any, z: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
        kw["initial_x"] = torch.zeros(z.shape[0], 64)
        return original(self, z, *a, **kw)

    monkeypatch.setattr(head_cls, "sample", fixed_noise)
    with torch.no_grad(), bind_inference_sampling(model):
        up, _reason = off.generate_voice_clone(
            model,
            TEXT,
            str(real["ref_wav"]),
            cfg_strength=0.0,
            diffusion_steps=1,
            stop_threshold=0.3,
            max_decode_length=30,
            max_audio_seconds=20,
        )
    with torch.no_grad():
        prompt = _prompt(model, real["ref_wav"], int(up.shape[0]))
    cands, _ = generate_groups(model, [prompt], RolloutConfig(group_size=2, stop_threshold=0.3))
    assert cands[0].frames == up.shape[0]
    assert float((cands[0].latents.cpu() - up).abs().max()) < 1e-2


def test_loss_on_real_model(real: dict[str, Any]) -> None:
    model = real["model"]
    model.train()
    with torch.no_grad():
        prompt = _prompt(model, real["ref_wav"], 10)

    def asr(wav: np.ndarray, sr: int, key: str) -> tuple[str, float]:
        return "今日はいい天気ですね", len(wav) / sr * 0.6

    loss = StopAwareGrowLoss(
        reference_model=real["ref"](),
        rollout={"group_size": 2},
        asr=CallableRewardAsr(asr),
        time_samples=2,
    )
    out = loss(model, {"prompts": [prompt]})
    assert all(torch.isfinite(v) for v in out.values())
    out["total"].backward()
    grads = {n.split(".")[0] for n, p in model.named_parameters() if p.grad is not None}
    assert {"lm", "audio_diffusion_head", "stop_predictor", "vae_to_lm"} <= grads
    model.zero_grad(set_to_none=True)
