"""Adoption-candidate loss for hojo_jp/train (LossModule protocol).

    loss_fn(model, batch) -> {"total": Tensor, "fm": Tensor, "stop": Tensor, ...}

Objective (verified by scripts/train_probe/probe.py, see
docs/research/train-step-feasibility.md):
  total = L_FM + L_stop                       (paper Eq. 2, lambda_LM = lambda_FM = 1,
                                               same as modeling.py _AUDIO_*_WEIGHT)
  L_FM  = official _hojo_dit_loss: t = sigmoid(N(0,1)), x_t = (1-t) xi + t x1,
          v* = x1 - xi, 10 time samples / frame, LM/speaker cond dropout 0.1
          with the distilled DiT conditions fixed to cfg_strength=0, dt=0
          (instantaneous, unguided velocity == plain flow matching)
  L_stop= official 2-class CE on target-audio positions

Two ways to feed the model; both keep one autograd graph through model.forward
so DDP gradient sync works:
  * raw batch  {"transcript", "wav", "wav_lengths", "ref_wav", "ref_wav_lengths"}
    -> official OnlineWavTtsModel.forward (VAE/ECAPA encode under no_grad inside).
       forward() is NOT decorated with no_grad (only the encoders are).
  * packed batch (output of _compile_batch; latents precomputed offline)
    -> wrap the model with HojoTrainForward so DDP sees forward().

Options implemented here (not in official code):
  pad_silence_frames: append N*1920 zero samples to each target wav before VAE
      encoding (raw batch only). Verified: tail latents converge to the VAE's
      silence mu, the speech prefix is unchanged, and the official packer then
      puts the stop label on the last silence frame (stop *after* silence).
  drop_truncated_stop: _compile_batch silently truncates at max_seq_len and then
      labels the cut position as "stop". Rows whose target was truncated get
      their stop=1 label removed (all positions become "continue").
"""

from __future__ import annotations

import functools
import math
from typing import Any, Mapping

import torch
from torch import nn

HOP = 1920  # 24 kHz / 12.5 Hz


def bind_dit_conditions(model: nn.Module, cfg_strength: float = 0.0, dt: float = 0.0,
                        dit_fp32: bool = True) -> None:
    """The public DiT is guidance-step distilled; the official loss omits cfg/dt -> ValueError.

    Bind them on the head instance (same pattern as model/hf_load.py does for sample()).
    Re-binding is idempotent.
    """
    inner = unwrap(model)
    head = inner.audio_diffusion_head
    head.__dict__.pop("_predict", None)
    base = functools.partial(
        type(head)._predict.__get__(head),
        cfg_strength=float(cfg_strength),
        dt=float(dt),
        validate_conditions=False,  # dt=0 is outside the inference-time range (0, 1]
    )
    if not dit_fp32:
        head._predict = base
        return

    def _predict_fp32(x, t, z, cond, **kw):
        # keep_hojo_fp32_modules only fixes the weight dtype; under autocast the DiT
        # matmuls still run in bf16. On MPS, bf16 autocast + no_grad makes the DiT
        # output NaN (verified); run the DiT outside autocast in fp32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            kw = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                  for k, v in kw.items()}
            return base(x.float(), t.float(), z.float(), cond.float(), **kw)

    head._predict = _predict_fp32


def unwrap(model: nn.Module) -> nn.Module:
    for _ in range(4):
        inner = getattr(model, "module", None) or getattr(model, "inner", None)
        if inner is None:
            break
        model = inner
    return model


class HojoTrainForward(nn.Module):
    """Thin wrapper: forward(**packed_batch) -> official _forward_multimodal_batch.

    Use this (and wrap *it* in DDP) when batches are already packed latents.
    state_dict keys gain an ``inner.`` prefix; save ``wrapper.inner.state_dict()``.
    """

    def __init__(self, inner: nn.Module, cfg_strength: float = 0.0, dt: float = 0.0):
        super().__init__()
        self.inner = inner
        bind_dit_conditions(inner, cfg_strength, dt)

    def forward(self, **packed):
        return self.inner._forward_multimodal_batch(**packed)


def _drop_truncated_stop(inner, packed: dict, wav_lengths: torch.Tensor) -> int:
    expected = torch.ceil(wav_lengths.float() / HOP).long().to(packed["audio_loss_mask"].device)
    got = packed["audio_loss_mask"].sum(dim=1)
    if got.shape[0] != expected.shape[0]:
        raise ValueError("_compile_batch dropped rows; cannot align truncation check")
    truncated = got < expected
    if bool(truncated.any()):
        packed["stop_labels"][truncated] = 0
    return int(truncated.sum())


class FlowMatchingStopLoss:
    """LossModule: official FM + stop loss with the distilled-DiT conditions fixed.

    kwargs (config): cfg_strength=0.0, dt=0.0, pad_silence_frames=0, drop_truncated_stop=True
    """

    def __init__(self, cfg_strength: float = 0.0, dt: float = 0.0,
                 pad_silence_frames: int = 0, drop_truncated_stop: bool = True):
        self.cfg_strength = float(cfg_strength)
        self.dt = float(dt)
        self.pad_silence_frames = int(pad_silence_frames)
        self.drop_truncated_stop = bool(drop_truncated_stop)
        self._bound_ids: set[int] = set()

    def _ensure_bound(self, model: nn.Module) -> None:
        inner = unwrap(model)
        if id(inner) not in self._bound_ids:
            bind_dit_conditions(inner, self.cfg_strength, self.dt)
            self._bound_ids.add(id(inner))

    def __call__(self, model: nn.Module, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        self._ensure_bound(model)
        inner = unwrap(model)
        n_trunc = 0
        if "transcript" in batch:
            wav, lens = batch["wav"], batch["wav_lengths"]
            if self.pad_silence_frames > 0:
                pad = self.pad_silence_frames * HOP
                wav = torch.nn.functional.pad(wav, (0, pad))
                # put the zeros right after each utterance (not after batch padding)
                out = torch.zeros_like(wav)
                for i, n in enumerate(lens.tolist()):
                    out[i, : int(n)] = wav[i, : int(n)]
                wav, lens = out, lens + pad
            if self.drop_truncated_stop:
                with torch.no_grad():
                    packed = inner._compile_batch(
                        transcript=list(batch["transcript"]), wav=wav, wav_lengths=lens,
                        ref_wav=batch["ref_wav"], ref_wav_lengths=batch["ref_wav_lengths"])
                n_trunc = _drop_truncated_stop(inner, packed, lens)
                out = self._packed_forward(model, packed)
            else:
                out = model(transcript=list(batch["transcript"]), wav=wav, wav_lengths=lens,
                            ref_wav=batch["ref_wav"], ref_wav_lengths=batch["ref_wav_lengths"])
        else:
            out = self._packed_forward(model, dict(batch))
        total = out.loss
        if not math.isfinite(float(total.detach())):
            # let the trainer's update_guard decide; still return the tensor
            pass
        return {
            "total": total,
            "fm": out.audio_diffusion_loss,
            "stop": out.stop_loss,
            "truncated_rows": torch.tensor(float(n_trunc)),
        }

    @staticmethod
    def _packed_forward(model: nn.Module, packed: dict):
        """Packed batches must pass through a DDP-visible forward() -> HojoTrainForward."""
        core = getattr(model, "module", model)
        if isinstance(core, HojoTrainForward):
            return model(**packed)
        if core is not model:  # DDP around the raw OnlineWavTtsModel
            raise TypeError("wrap the model in HojoTrainForward before DDP for packed batches")
        return core._forward_multimodal_batch(**packed)  # single process: no sync needed

    @staticmethod
    def batch_size(batch: Mapping[str, Any]) -> int:
        if "transcript" in batch:
            return len(batch["transcript"])
        return int(batch["input_text_ids"].shape[0])
