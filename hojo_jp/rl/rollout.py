"""Group rollouts with the policy's current weights (closed-loop AR, as the evaluation).

Same per-frame computation as ``utils.infer_qwtts_rvq.generate_voice_clone`` (what
``HojoArSynthesizer`` runs during the in-training evaluation):

1. the prefix goes through ``_build_inputs_embeds`` and the LM once;
2. per frame: ``P(stop) = softmax(stop_predictor(h))[1]``; the DiT samples one scaled frame
   from ``h``, the previous scaled frame (zeros for the first) and the speaker embedding, with
   the distilled guidance bound on ``head.sample`` (:func:`bind_inference_sampling`, outer
   ``cfg=0``, ``diffusion_steps`` Euler steps); the unscaled frame is fed back through
   ``embed_acoustic_latents``;
3. stop after the frame whose ``P(stop) >= stop_threshold`` (the frame is kept), or at
   ``max_seq_len``, or at the frame budget.

Differences, all of which leave each row's math unchanged:

* the prompt comes from precomputed latents / ECAPA (:mod:`hojo_jp.rl.data`), not a wav file;
* ``G`` candidates of ``P`` prompts run as one batch (``P*G`` rows). With
  ``batch_prompts: true`` prompts of different prefix lengths are left-padded and the
  positions are passed explicitly (``tests/rl/test_rollout.py`` checks equality with the
  unbatched loop on a real Qwen3 block);
* the frame budget is ``RlPromptDataset.max_frames`` (from the ground-truth length) instead of
  the text-length estimate;
* every frame's ``P(stop)`` is kept.

Candidates differ only through the DiT noise (global torch RNG).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class RolloutConfig:
    group_size: int = 8  # G
    diffusion_steps: int = 1  # as the evaluation (distilled 1-step)
    stop_threshold: float = 0.3  # as the evaluation hook
    guidance: float | None = None  # None: package inference_defaults.cfg_strength (2.0)
    min_frames: int = 1
    batch_prompts: bool = True  # all P*G rows in one AR loop (left padding)
    autocast: bool = False  # False: fp32 like the evaluation; True: keep the trainer's autocast
    max_frames_cap: int = 750  # upstream max_decode_length

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> RolloutConfig:
        raw = dict(raw or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise KeyError(f"unknown rollout option(s) {unknown}; known: {sorted(known)}")
        cfg = cls(**raw)
        if cfg.group_size < 2:
            raise ValueError("group_size must be >= 2 (advantages are group-relative)")
        return cfg


@dataclass
class Candidate:
    prompt: int  # index into the prompt list
    latents: torch.Tensor  # [N, 64] unscaled VAE mu (float32, on the rollout device)
    stop_probs: torch.Tensor  # [N] P(stop) at each frame (float32, cpu)
    stop_reason: str
    stopped: bool  # the stop head fired (not budget / max_seq_len)

    @property
    def frames(self) -> int:
        return int(self.latents.shape[0])


@contextlib.contextmanager
def eval_mode(model: nn.Module) -> Iterator[None]:
    """``model.eval()`` and restore every module's own ``training`` flag afterwards."""
    flags = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for m, flag in flags:
            m.training = flag


def _prompt_tensors(prompt: Mapping[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "ids": prompt["prefix_ids"].to(device),
        "bits": prompt["prefix_bits"].to(device),
        "speech": prompt["prefix_speech"].to(device),
        "spk": prompt["prefix_spk"].to(device),
        "speaker": prompt["speaker"].to(device=device, dtype=torch.float32),
    }


def _left_pad_rows(
    rows: Sequence[dict[str, torch.Tensor]], pad_ids: Sequence[int], device: torch.device
) -> dict[str, torch.Tensor]:
    """Left-pad prefixes to one length; ``attention_mask`` 0 on pads."""
    lmax = max(int(r["ids"].shape[0]) for r in rows)
    n = len(rows)
    d = int(rows[0]["bits"].shape[-1])
    ids = torch.empty(n, lmax, dtype=torch.long, device=device)
    bits = torch.zeros(n, lmax, d, dtype=torch.float32, device=device)
    speech = torch.zeros(n, lmax, dtype=torch.bool, device=device)
    spk = torch.zeros(n, lmax, dtype=torch.bool, device=device)
    mask = torch.zeros(n, lmax, dtype=torch.long, device=device)
    for i, (r, pad) in enumerate(zip(rows, pad_ids, strict=True)):
        L = int(r["ids"].shape[0])
        ids[i].fill_(int(pad))
        ids[i, lmax - L :] = r["ids"]
        bits[i, lmax - L :] = r["bits"].float()
        speech[i, lmax - L :] = r["speech"]
        spk[i, lmax - L :] = r["spk"]
        mask[i, lmax - L :] = 1
    return {
        "ids": ids,
        "bits": bits,
        "speech": speech,
        "spk": spk,
        "mask": mask,
        "speaker": torch.stack([r["speaker"] for r in rows], 0),
    }


@torch.no_grad()
def _ar_loop(
    inner: Any,
    batch: dict[str, torch.Tensor],
    prefix_lens: Sequence[int],
    budgets: Sequence[int],
    cfg: RolloutConfig,
) -> list[tuple[torch.Tensor, torch.Tensor, str, bool]]:
    """Closed-loop AR over the rows of ``batch`` (left-padded); one result per row."""
    device = batch["ids"].device
    n = int(batch["ids"].shape[0])
    mask = batch["mask"]
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    embeds = inner._build_inputs_embeds(
        input_text_ids=batch["ids"],
        input_audio_bits=batch["bits"],
        speech_mask=batch["speech"],
        speaker_linear_mask=batch["spk"],
        speaker_embeddings=batch["speaker"],
    )
    out = inner.lm.model(
        inputs_embeds=embeds,
        attention_mask=mask,
        position_ids=pos,
        use_cache=True,
        return_dict=True,
    )
    hidden = out.last_hidden_state[:, -1, :]
    cache = out.past_key_values
    last_pos = pos[:, -1]
    head = inner.audio_diffusion_head
    ch = int(getattr(head, "ch_target", 64))
    prev = torch.zeros(n, ch, device=device, dtype=torch.float32)
    speaker = batch["speaker"].float()
    max_seq_len = int(inner.max_seq_len)
    budgets_t = torch.tensor(list(budgets), device=device)
    prefix_t = torch.tensor(list(prefix_lens), device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)
    n_frames = torch.zeros(n, dtype=torch.long, device=device)
    reasons: list[str] = [""] * n
    stopped = [False] * n
    lat_steps: list[torch.Tensor] = []
    prob_steps: list[torch.Tensor] = []
    max_prob = torch.zeros(n, device=device)
    horizon = int(min(max(budgets), cfg.max_frames_cap))
    for step in range(horizon):
        stop_prob = F.softmax(inner.stop_predictor(hidden).float(), dim=-1)[:, 1]
        max_prob = torch.maximum(max_prob, torch.where(active, stop_prob, max_prob))
        sampled = head.sample(
            hidden.reshape(n, -1).float(),
            cfg=0.0,
            num_sampling_steps=int(cfg.diffusion_steps),
            cond=prev,
            speaker_embedding=speaker,
            sway_sampling_coefficient=0.0,
        )
        if sampled.dim() == 3:
            sampled = sampled[:, 0, :]
        sampled = sampled.float()
        unscaled = inner._unscale_acoustic_latents(sampled).float()
        lat_steps.append(unscaled)
        prob_steps.append(stop_prob)
        n_frames = n_frames + active.long()
        k = step + 1
        fire = active & (stop_prob >= float(cfg.stop_threshold)) & (k >= cfg.min_frames)
        at_seq = active & ~fire & (prefix_t + k >= max_seq_len)
        at_budget = active & ~fire & ~at_seq & ((k >= budgets_t) | (k >= horizon))
        done = fire | at_seq | at_budget
        if bool(done.any()):
            probs_cpu = stop_prob.detach().float().cpu()
            maxp_cpu = max_prob.detach().float().cpu()
            for i in torch.nonzero(done).flatten().tolist():
                if bool(fire[i]):
                    reasons[i] = f"stop_at_{k}_p{float(probs_cpu[i]):.3f}"
                    stopped[i] = True
                elif bool(at_seq[i]):
                    reasons[i] = "max_seq_len"
                else:
                    reasons[i] = f"budget_{k}_max_stop_p{float(maxp_cpu[i]):.3f}"
        active = active & ~done
        if not bool(active.any()):
            break
        prev = sampled
        next_embed = inner.embed_acoustic_latents(unscaled).to(embeds.dtype).unsqueeze(1)
        mask = torch.cat([mask, torch.ones(n, 1, dtype=mask.dtype, device=device)], dim=1)
        last_pos = last_pos + 1
        out = inner.lm.model(
            inputs_embeds=next_embed,
            attention_mask=mask,
            position_ids=last_pos.unsqueeze(1),
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        hidden = out.last_hidden_state[:, -1, :]
        cache = out.past_key_values
    lat = torch.stack(lat_steps, dim=1)  # [n, steps, 64]
    probs = torch.stack(prob_steps, dim=1).float().cpu()
    counts = n_frames.tolist()
    return [
        (lat[i, : counts[i]].contiguous(), probs[i, : counts[i]].clone(), reasons[i], stopped[i])
        for i in range(n)
    ]


def generate_groups(
    model: nn.Module, prompts: Sequence[Mapping[str, Any]], cfg: RolloutConfig
) -> tuple[list[Candidate], dict[str, float]]:
    """``G`` candidates per prompt (prompt-major order: prompt 0's G, then prompt 1's ...)."""
    from hojo_jp.train.losses import unwrap
    from hojo_jp.train.tts_eval import bind_inference_sampling

    inner: Any = unwrap(model)
    device = next(inner.parameters()).device
    t0 = time.perf_counter()
    g = int(cfg.group_size)
    tensors = [_prompt_tensors(p, device) for p in prompts]
    autocast = (
        contextlib.nullcontext()
        if cfg.autocast
        else torch.autocast(device_type=device.type, enabled=False)
    )
    results: list[tuple[torch.Tensor, torch.Tensor, str, bool]] = []
    with eval_mode(inner), torch.no_grad(), bind_inference_sampling(inner, cfg.guidance), autocast:
        groups = (
            [list(range(len(prompts)))] if cfg.batch_prompts else [[i] for i in range(len(prompts))]
        )
        for group in groups:
            rows = [tensors[i] for i in group for _ in range(g)]
            pads = [int(prompts[i]["pad_token_id"]) for i in group for _ in range(g)]
            batch = _left_pad_rows(rows, pads, device)
            lens = [int(tensors[i]["ids"].shape[0]) for i in group for _ in range(g)]
            budgets = [int(prompts[i]["max_frames"]) for i in group for _ in range(g)]
            results.extend(_ar_loop(inner, batch, lens, budgets, cfg))
    cands = [
        Candidate(prompt=i // g, latents=lat, stop_probs=pr, stop_reason=reason, stopped=st)
        for i, (lat, pr, reason, st) in enumerate(results)
    ]
    frames = [c.frames for c in cands]
    stats = {
        "rollout_s": time.perf_counter() - t0,
        "frames_mean": float(sum(frames) / len(frames)),
        "frames_max": float(max(frames)),
        "stop_fail_rate": float(sum(not c.stopped for c in cands) / len(cands)),
    }
    return cands, stats


__all__ = ["Candidate", "RolloutConfig", "eval_mode", "generate_groups"]
