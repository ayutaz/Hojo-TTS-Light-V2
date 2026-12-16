"""Teacher-forced forward over rollout candidates (policy with gradients, reference without).

Each candidate becomes one packed row in the SFT layout (``hojo_jp.train.packing.pack_example``):
its prompt prefix followed by its own generated latents as the "target audio". The LM therefore
sees exactly the inputs it saw during the rollout (the generated frames were fed back
unchanged), so the hidden state at frame ``j`` is the one that produced frame ``j``
(``tests/rl/test_rollout.py`` checks that the stop probabilities match the rollout's).

Per frame the DiT is evaluated as in ADR-007's FM: ``x_t = (1-t) xi + t x1``,
``v* = x1 - xi`` with ``x1`` the scaled generated frame, ``t = sigmoid(N(0,1))``, ``K`` time
samples per frame, the distilled DiT bound to ``cfg_strength=0, dt=0`` (``bind_dit_conditions``,
fp32 outside autocast). The previous-frame condition and the speaker rows come from the official
``_pack_target_audio_for_diffusion`` (scaled previous frame, zeros for the first frame). The
noise and ``t`` are drawn by the caller and shared by the policy and the reference so the
W2 term compares velocities at the same point.

DDP: :func:`enable_rl_forward` routes ``model(rl_packed=...)`` to :func:`teacher_forced` so
the call goes through the DDP wrapper (gradients synchronised). Parameter names are unchanged.
"""

from __future__ import annotations

import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

_RL_FLAG = "_hojo_rl_forward"


@dataclass
class PackedCandidates:
    tensors: dict[str, torch.Tensor]  # the 6 inputs of the LM + audio_labels / audio_loss_mask
    frames: torch.Tensor  # [R] frames per row
    frame_row: torch.Tensor  # [M] row index of every target frame (row-major order)


def pack_candidates(
    prompts: Sequence[Mapping[str, Any]],
    prompt_index: Sequence[int],
    latents: Sequence[torch.Tensor],
    device: torch.device,
) -> PackedCandidates:
    """Right-padded rows ``prefix | generated latents`` shifted by one (``pack_example``)."""
    rows: list[dict[str, torch.Tensor]] = []
    frames = []
    for pi, lat in zip(prompt_index, latents, strict=True):
        p = prompts[pi]
        n = int(lat.shape[0])
        if n < 1:
            raise ValueError("candidate without frames")
        pid = p["prefix_ids"].to(device)
        L = int(pid.shape[0])
        audio_pad = int(p["audio_pad_token_id"])
        full_ids = torch.cat([pid, torch.full((n,), audio_pad, dtype=torch.long, device=device)])
        full_bits = torch.cat([p["prefix_bits"].to(device).float(), lat.to(device).float()])
        full_speech = torch.cat(
            [p["prefix_speech"].to(device), torch.ones(n, dtype=torch.bool, device=device)]
        )
        full_spk = torch.cat(
            [p["prefix_spk"].to(device), torch.zeros(n, dtype=torch.bool, device=device)]
        )
        target = torch.zeros(L + n, dtype=torch.bool, device=device)
        target[L:] = True
        rows.append(
            {
                "input_text_ids": full_ids[:-1],
                "input_audio_bits": full_bits[:-1],
                "speech_mask": full_speech[:-1],
                "speaker_linear_mask": full_spk[:-1],
                "attention_mask": torch.ones(L + n - 1, dtype=torch.long, device=device),
                "audio_labels": full_bits[1:],
                "audio_loss_mask": target[1:],
                "pad": torch.tensor(int(p["pad_token_id"])),
            }
        )
        frames.append(n)
    pad_values: dict[str, float | int | bool] = {
        "input_audio_bits": 0.0,
        "speech_mask": False,
        "speaker_linear_mask": False,
        "attention_mask": 0,
        "audio_labels": 0.0,
        "audio_loss_mask": False,
    }
    seq = torch.nn.utils.rnn.pad_sequence
    out: dict[str, torch.Tensor] = {
        k: seq([r[k] for r in rows], batch_first=True, padding_value=v)
        for k, v in pad_values.items()
    }
    lmax = int(out["attention_mask"].shape[1])
    ids = torch.empty(len(rows), lmax, dtype=torch.long, device=device)
    for i, r in enumerate(rows):
        ids[i].fill_(int(r["pad"]))
        ids[i, : r["input_text_ids"].shape[0]] = r["input_text_ids"]
    out["input_text_ids"] = ids
    out["speaker_embeddings"] = torch.stack(
        [prompts[pi]["speaker"].to(device=device, dtype=torch.float32) for pi in prompt_index], 0
    )
    frames_t = torch.tensor(frames, dtype=torch.long, device=device)
    frame_row = torch.repeat_interleave(torch.arange(len(rows), device=device), frames_t)
    return PackedCandidates(out, frames_t, frame_row)


def teacher_forced(
    inner: Any,
    packed: Mapping[str, torch.Tensor],
    t: torch.Tensor,
    noise: torch.Tensor,
    time_samples: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(v_pred [M*K,1,64], v_target [M*K,1,64], stop_logits [M,2] fp32)``."""
    embeds = inner._build_inputs_embeds(
        input_text_ids=packed["input_text_ids"],
        input_audio_bits=packed["input_audio_bits"],
        speech_mask=packed["speech_mask"],
        speaker_linear_mask=packed["speaker_linear_mask"],
        speaker_embeddings=packed["speaker_embeddings"],
    )
    out = inner.lm.model(
        inputs_embeds=embeds,
        attention_mask=packed["attention_mask"],
        use_cache=False,
        return_dict=True,
    )
    hidden = out.last_hidden_state
    mask = packed["audio_loss_mask"]
    diff = inner._pack_target_audio_for_diffusion(
        hidden_states=hidden,
        audio_labels=packed["audio_labels"],
        audio_loss_mask=mask,
        speaker_embeddings=packed["speaker_embeddings"],
    )
    if diff is None:
        raise ValueError("no target frames in the packed candidates")
    target, cond, prev, speaker = diff
    x1 = inner._to_dit_patch(target.float())
    prev_patch = inner._to_dit_patch(prev.float())
    z = cond.reshape(cond.size(0), -1).float()
    spk = speaker.float()
    k = int(time_samples)
    if k > 1:
        x1 = x1.repeat_interleave(k, dim=0)
        prev_patch = prev_patch.repeat_interleave(k, dim=0)
        z = z.repeat_interleave(k, dim=0)
        spk = spk.repeat_interleave(k, dim=0)
    if t.shape[0] != x1.shape[0] or noise.shape != x1.shape:
        raise ValueError(
            f"t/noise shapes {tuple(t.shape)}/{tuple(noise.shape)} vs {tuple(x1.shape)}"
        )
    tv = t.view(-1, 1, 1).float()
    xt = (1.0 - tv) * noise + tv * x1
    v_target = x1 - noise
    v_pred = inner.audio_diffusion_head._predict(
        xt, t.float(), z, prev_patch, speaker_embedding=spk
    )
    stop_logits = inner.stop_predictor(hidden[mask]).float()
    return v_pred.float(), v_target.float(), stop_logits


def enable_rl_forward(model: nn.Module) -> nn.Module:
    """``model(rl_packed=..., rl_t=..., rl_noise=..., rl_time_samples=K)`` -> :func:`teacher_forced`.

    Wraps the current (instance-level) ``forward``; every other call is unchanged.
    """
    if getattr(model, _RL_FLAG, False):
        return model
    previous = model.forward

    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        if "rl_packed" in kwargs:
            return teacher_forced(
                self,
                kwargs["rl_packed"],
                kwargs["rl_t"],
                kwargs["rl_noise"],
                int(kwargs["rl_time_samples"]),
            )
        return previous(*args, **kwargs)

    setattr(model, "forward", types.MethodType(forward, model))  # noqa: B010
    setattr(model, _RL_FLAG, True)
    return model


def run_teacher_forced(
    model: nn.Module,
    packed: Mapping[str, torch.Tensor],
    t: torch.Tensor,
    noise: torch.Tensor,
    time_samples: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Through ``model.forward`` when it can (DDP), else directly on the unwrapped model."""
    from hojo_jp.train.losses import unwrap

    inner = unwrap(model)
    if getattr(inner, _RL_FLAG, False):
        out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = model(
            rl_packed=packed, rl_t=t, rl_noise=noise, rl_time_samples=time_samples
        )
        return out
    if inner is not model:
        raise TypeError("under DDP call enable_rl_forward(model) before wrapping")
    return teacher_forced(inner, packed, t, noise, time_samples)


__all__ = [
    "PackedCandidates",
    "enable_rl_forward",
    "pack_candidates",
    "run_teacher_forced",
    "teacher_forced",
]
