"""Stop-Aware GROW loss (LossModule for ``hojo_jp.train.Trainer``).

One call = one micro-batch of ``P`` prompts:

1. **rollout** (:mod:`hojo_jp.rl.rollout`): ``G`` candidates per prompt with the current
   weights, ``eval()`` + ``no_grad``, fp32, the evaluation's closed-loop AR;
2. **decode** each candidate with the frozen VAE decoder (24 kHz);
3. **rewards** (:mod:`hojo_jp.rl.rewards`): reading CER from the reward ASR (not the
   evaluation's), speaker similarity from the model's own ECAPA, end-of-sentence penalties
   ``p_ins / p_miss / p_over`` (+ ``p_nostop``), group z-scores -> ``w_stop`` (Eq. 12);
4. **loss** on the candidates, teacher-forced through the policy (with gradients) and the frozen
   reference (W2 anchor):

   ``L = mean_k[ w_k * FM_k ] + beta_w2 * mean_k[ W2_k ] + lambda_stop * CE_stop``

   * ``FM_k = mean_{j, s} ||v_theta(x_t, t | h_j, s, p_{j-1}) - (x1 - xi)||^2_D`` over the
     frames ``j`` of candidate ``k`` and ``K`` time samples ``s`` (paper Eq. 8, ``||.||_D`` =
     mean over the 64 dims), ``x1`` = the candidate's own scaled latents;
   * ``W2_k`` = the same mean of ``||v_theta - v_ref||^2`` at the same ``(x_t, t)``;
   * ``CE_stop``: 2-class CE of the stop head on the frames given by the frame-level stop
     targets (``"end"``: continue until ``t_end + stop_pad_s``, stop there; ``"early"``:
     continue on every frame of a clean prefix that stopped too soon), mean over frames.

``w`` is a constant (no gradient). Negative weights push ``FM_k`` *up*, a term without a lower
bound; ``beta_w2 * W2_k`` only bounds it while ``|w_k| < lambda_grow^-1 * beta_w2``
(``-|w| ||v - u||^2 + beta ||v - v_ref||^2`` is bounded below iff ``|w| < beta``). With
``adv_clip`` 3 and ``beta_w2`` 1 the J1 run diverged after ~440 updates (FM 0.6 -> 7, grad 11), so
``neg_weight_cap`` clips negative weights to ``-neg_weight_cap`` (must be ``< beta_w2 / lambda_grow``).
Each candidate counts once in the FM / W2 means regardless
of its length (a runaway candidate cannot dominate the batch).

Returned keys (logged by the trainer as ``loss/<key>``): ``total``, ``grow``, ``fm``, ``w2``,
``stop_sup``, rewards (``cer``, ``sim``, ``r_end``, ``p_ins``, ``p_miss``, ``p_over``,
``nostop``), advantages, rollout statistics and timings.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from torch import nn

from hojo_jp.rl.asr import RewardAsr, build_reward_asr
from hojo_jp.rl.forward import pack_candidates, run_teacher_forced, teacher_forced
from hojo_jp.rl.rewards import (
    CandidateReward,
    RewardConfig,
    candidate_reward,
    group_advantages,
    speech_end_seconds,
    stop_labels,
)
from hojo_jp.rl.rollout import Candidate, RolloutConfig, eval_mode, generate_groups
from hojo_jp.train.losses import bind_dit_conditions, unwrap

DEFAULT_ASR: dict[str, Any] = {
    "backend": "faster_whisper",
    "model": "large-v3-turbo",
    "device": "cuda",
    "compute_type": "float16",
    "beam_size": 1,
    "word_timestamps": True,
}


class StopAwareGrowLoss(nn.Module):
    """See the module docstring. ``reference_model`` is set by :mod:`hojo_jp.rl.cli`."""

    def __init__(
        self,
        *,
        reference_model: nn.Module | None = None,
        rollout: Mapping[str, Any] | None = None,
        reward: Mapping[str, Any] | None = None,
        asr: Mapping[str, Any] | RewardAsr | None = None,
        beta_w2: float = 1.0,
        lambda_stop: float = 1.0,
        lambda_grow: float = 1.0,
        neg_weight_cap: float | None = None,
        time_samples: int = 4,
        cfg_strength: float = 0.0,
        dt: float = 0.0,
        dit_fp32: bool = True,
        reading_converter: str | None = "pyopenjtalk_cutetts",
        sim_reference: str = "stored",
        log_dir: str | None = None,
        log_rollouts_every: int = 20,
        log_rollouts_prompts: int = 2,
    ) -> None:
        super().__init__()
        self.rollout_cfg = RolloutConfig.from_mapping(rollout)
        self.reward_cfg = RewardConfig.from_mapping(reward)
        self._asr_spec = asr if asr is not None else dict(DEFAULT_ASR)
        self._asr: RewardAsr | None = None
        self.beta_w2 = float(beta_w2)
        self.lambda_stop = float(lambda_stop)
        self.lambda_grow = float(lambda_grow)
        self.neg_weight_cap = None if neg_weight_cap is None else float(neg_weight_cap)
        if self.neg_weight_cap is not None:
            if self.neg_weight_cap < 0:
                raise ValueError("neg_weight_cap must be >= 0")
            if self.beta_w2 > 0 and self.lambda_grow * self.neg_weight_cap >= self.beta_w2:
                raise ValueError(
                    "lambda_grow * neg_weight_cap must be < beta_w2 (otherwise the loss has no "
                    "lower bound on negatively weighted candidates)"
                )
        self.time_samples = int(time_samples)
        self.cfg_strength = float(cfg_strength)
        self.dt = float(dt)
        self.dit_fp32 = bool(dit_fp32)
        self.reading_name = reading_converter
        if sim_reference not in ("stored", "decoded"):
            raise ValueError("sim_reference must be 'stored' or 'decoded'")
        self.sim_reference = sim_reference
        if self.beta_w2 > 0 and reference_model is None:
            raise ValueError("beta_w2 > 0 needs reference_model (built by hojo_jp.rl.cli)")
        self.reference = reference_model
        if self.reference is not None:
            self.reference.requires_grad_(False)
            self.reference.eval()
        self.log_path = Path(log_dir) / "rl_rollouts.jsonl" if log_dir else None
        self.log_rollouts_every = int(log_rollouts_every)
        self.log_rollouts_prompts = int(log_rollouts_prompts)
        self._calls = 0
        self._bound: set[int] = set()

    # ------------------------------------------------------------------ helpers
    def train(self, mode: bool = True) -> StopAwareGrowLoss:
        super().train(mode)
        if self.reference is not None:
            self.reference.eval()  # the reference never leaves eval()
        return self

    def _bind(self, inner: nn.Module) -> None:
        if id(inner) not in self._bound:
            bind_dit_conditions(inner, self.cfg_strength, self.dt, self.dit_fp32)
            self._bound.add(id(inner))

    def asr(self) -> RewardAsr:
        if self._asr is None:
            self._asr = build_reward_asr(self._asr_spec)
            logger.info("reward ASR: {}", self._asr.describe())
        return self._asr

    def _reading(self) -> Any:
        if not self.reading_name:
            return None
        from hojo_jp.eval.reading import get_reading_converter

        return get_reading_converter(self.reading_name)

    def units(self, text: str) -> str:
        """Reading units (hiragana without punctuation) or the CuteTTS-normalised surface."""
        from hojo_jp.eval.textnorm import normalize_cutetts

        conv = self._reading()
        return normalize_cutetts(conv(text)) if conv is not None else normalize_cutetts(text)

    @staticmethod
    def batch_size(batch: Mapping[str, Any]) -> int:
        return len(batch["prompts"])

    # ------------------------------------------------------------------ audio
    @torch.no_grad()
    def _decode(self, inner: Any, latents: Sequence[torch.Tensor]) -> list[np.ndarray]:
        decoder = inner.wav_encoder["decoder"]
        dev = next(decoder.parameters()).device
        out = []
        with torch.autocast(device_type=dev.type, enabled=False):
            for lat in latents:
                z = lat.to(device=dev, dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                wav = decoder(z)
                out.append(wav.reshape(-1).float().cpu().numpy())
        return out

    @torch.no_grad()
    def _speaker(self, inner: Any, wavs: Sequence[np.ndarray]) -> torch.Tensor:
        lens = torch.tensor([max(1, len(w)) for w in wavs], dtype=torch.long)
        pad = torch.zeros(len(wavs), int(lens.max()), dtype=torch.float32)
        for i, w in enumerate(wavs):
            if len(w):
                pad[i, : len(w)] = torch.from_numpy(np.asarray(w, dtype=np.float32))
        dev = next(inner.parameters()).device
        with torch.autocast(device_type=dev.type, enabled=False):
            emb = inner._encode_speaker_embeddings(pad, lens).float()
        return F.normalize(emb.cpu(), dim=-1)

    # ------------------------------------------------------------------ rewards
    def score(
        self,
        inner: Any,
        prompts: Sequence[Mapping[str, Any]],
        cands: Sequence[Candidate],
    ) -> tuple[list[CandidateReward], list[str], dict[str, float]]:
        cfg = self.reward_cfg
        sr = int(getattr(inner.wav_encoder, "sample_rate", 24000))
        t0 = time.perf_counter()
        wavs = self._decode(inner, [c.latents for c in cands])
        t_dec = time.perf_counter() - t0
        t1 = time.perf_counter()
        keys = [f"{prompts[c.prompt].get('uid', c.prompt)}#{i}" for i, c in enumerate(cands)]
        asr = self.asr().transcribe(wavs, sr, keys)
        t_asr = time.perf_counter() - t1
        t2 = time.perf_counter()
        gen = self._speaker(inner, wavs)
        if self.sim_reference == "decoded":
            refs_wav = self._decode(inner, [p["ref_latents"] for p in prompts])
            ref_emb = self._speaker(inner, refs_wav)
        else:
            ref_emb = F.normalize(
                torch.stack([p["speaker"].detach().float().cpu() for p in prompts]), dim=-1
            )
        sims = (gen * ref_emb[[c.prompt for c in cands]]).sum(-1).tolist()
        t_spk = time.perf_counter() - t2
        ref_units = [self.units(str(p["reward_text"])) for p in prompts]
        rewards = []
        hyps = []
        for c, w, a, s in zip(cands, wavs, asr, sims, strict=True):
            hyps.append(a.text)
            rewards.append(
                candidate_reward(
                    ref_units[c.prompt],
                    self.units(a.text) if a.text else "",
                    sim=float(s),
                    duration_s=len(w) / sr,
                    speech_end_s=speech_end_seconds(w, sr, cfg),
                    asr_end_s=a.end_s,
                    stopped=c.stopped,
                    frames=c.frames,
                    cfg=cfg,
                )
            )
        times = {
            "decode_s": t_dec,
            "asr_s": t_asr,
            "speaker_s": t_spk,
            "reward_s": time.perf_counter() - t0,
        }
        return rewards, hyps, times

    # ------------------------------------------------------------------ loss
    def forward(self, model: nn.Module, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        inner: Any = unwrap(model)
        self._bind(inner)
        if self.reference is not None:
            self._bind(self.reference)
        prompts = list(batch["prompts"])
        device = next(inner.parameters()).device

        cands, roll_stats = generate_groups(model, prompts, self.rollout_cfg)
        with eval_mode(inner):
            rewards, hyps, times = self.score(inner, prompts, cands)
        adv = group_advantages(rewards, [c.prompt for c in cands], self.reward_cfg)
        w = torch.tensor(adv.w, dtype=torch.float32, device=device)
        if self.neg_weight_cap is not None:
            w = w.clamp(min=-self.neg_weight_cap)

        packed = pack_candidates(
            prompts, [c.prompt for c in cands], [c.latents for c in cands], device
        )
        m = int(packed.frame_row.shape[0])
        k = self.time_samples
        ch = int(getattr(inner.audio_diffusion_head, "ch_target", 64))
        t = torch.sigmoid(torch.randn(m * k, device=device, dtype=torch.float32))
        noise = torch.randn(m * k, 1, ch, device=device, dtype=torch.float32)
        v_pred, v_target, stop_logits = run_teacher_forced(model, packed.tensors, t, noise, k)

        n_rows = len(cands)
        frame_of_sample = packed.frame_row.repeat_interleave(k) if k > 1 else packed.frame_row
        counts = (packed.frames * k).float()

        def per_row(err: torch.Tensor) -> torch.Tensor:
            s = torch.zeros(n_rows, device=device, dtype=torch.float32)
            s = s.index_add(0, frame_of_sample, err)
            return s / counts

        fm_row = per_row(((v_pred - v_target) ** 2).mean(dim=(1, 2)))
        grow = (w * fm_row).mean()
        total = self.lambda_grow * grow
        w2 = torch.zeros((), device=device)
        if self.reference is not None:
            ref_inner: Any = self.reference
            with torch.no_grad():
                v_ref, _, _ = teacher_forced(ref_inner, packed.tensors, t, noise, k)
            w2_row = per_row(((v_pred - v_ref.detach()) ** 2).mean(dim=(1, 2)))
            w2 = w2_row.mean()
            if self.beta_w2 > 0:
                total = total + self.beta_w2 * w2

        stop_ce, stop_frames, stop_pos = self._stop_term(rewards, packed, stop_logits, device)
        if self.lambda_stop > 0 and stop_frames > 0:
            total = total + self.lambda_stop * stop_ce

        self._calls += 1
        self._maybe_log(prompts, cands, rewards, hyps, adv.w)
        r = rewards
        stats: dict[str, float] = {
            "fm": float(fm_row.detach().mean()),
            "cer": float(np.mean([x.cer for x in r])),
            "sim": float(np.mean([x.sim for x in r])),
            "r_end": float(np.mean([x.r_end for x in r])),
            "p_ins": float(np.mean([x.p_ins for x in r])),
            "p_miss": float(np.mean([x.p_miss for x in r])),
            "p_over": float(np.mean([x.p_over for x in r])),
            "nostop": float(np.mean([x.p_nostop for x in r])),
            "c_rate": float(np.mean([x.c for x in r])),
            "adv_abs": float(np.mean(np.abs(adv.w))),
            "zero_var_groups": float(adv.zero_var_groups),
            "stop_frames": float(stop_frames),
            "stop_pos": float(stop_pos),
            "stop_end": float(sum(x.stop_mode == "end" for x in r)),
            "stop_early": float(sum(x.stop_mode == "early" for x in r)),
            "candidates": float(n_rows),
            **roll_stats,
            **times,
        }
        out = {
            "total": total,
            "grow": grow.detach(),
            "w2": w2.detach(),
            "stop_sup": stop_ce.detach(),
        }
        out.update({key: torch.tensor(val, device=device) for key, val in stats.items()})
        return out

    def _stop_term(
        self,
        rewards: Sequence[CandidateReward],
        packed: Any,
        stop_logits: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, int, int]:
        """Frame-level stop CE (mean over supervised frames), #frames, #positive labels."""
        starts = torch.cumsum(packed.frames, 0) - packed.frames
        idx: list[torch.Tensor] = []
        lab: list[torch.Tensor] = []
        for row, rw in enumerate(rewards):
            labels = stop_labels(rw)
            if labels is None:
                continue
            s = int(starts[row])
            idx.append(torch.arange(s, s + len(labels), device=device))
            lab.append(torch.from_numpy(labels).to(device))
        if not idx:
            return stop_logits.sum() * 0.0, 0, 0
        ii = torch.cat(idx)
        yy = torch.cat(lab)
        ce = F.cross_entropy(stop_logits[ii].float(), yy)
        return ce, int(ii.numel()), int(yy.sum())

    def _maybe_log(
        self,
        prompts: Sequence[Mapping[str, Any]],
        cands: Sequence[Candidate],
        rewards: Sequence[CandidateReward],
        hyps: Sequence[str],
        w: np.ndarray,
    ) -> None:
        if self.log_path is None or self.log_rollouts_every <= 0:
            return
        if (self._calls - 1) % self.log_rollouts_every != 0:
            return
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            for i, (c, rw, hyp) in enumerate(zip(cands, rewards, hyps, strict=True)):
                if c.prompt >= self.log_rollouts_prompts:
                    continue
                p = prompts[c.prompt]
                row = {
                    "call": self._calls,
                    "uid": p.get("uid"),
                    "ref_uid": p.get("ref_uid"),
                    "reward_text": p.get("reward_text"),
                    "hypothesis": hyp,
                    "frames": c.frames,
                    "gt_frames": p.get("gt_frames"),
                    "max_frames": p.get("max_frames"),
                    "stop_reason": c.stop_reason,
                    "w": float(w[i]),
                    **{k: v for k, v in rw.as_dict().items() if k != "extra"},
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


__all__ = ["DEFAULT_ASR", "StopAwareGrowLoss"]
