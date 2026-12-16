"""Flow-matching + stop loss for OnlineWavTtsModel (LossModule).

Port of ``scripts/train_probe/losses.py: FlowMatchingStopLoss`` (verified in
``docs/research/train-step-feasibility.md``)::

    total = L_FM + L_stop                     (paper Eq. 2, both weights 1 as in modeling.py)
    L_FM  = official ``_hojo_dit_loss`` with the distilled-DiT conditions fixed to
            cfg_strength=0, dt=0 (instantaneous, unguided velocity == plain flow matching)
    L_stop= official 2-class CE on the target-audio positions

The public DiT is guidance-step distilled; the official loss calls ``head._predict``
without ``cfg_strength`` / ``dt`` and raises. :func:`bind_dit_conditions` binds them with
``functools.partial`` on the head instance (the trick ``model/hf_load.py`` uses for
``head.sample``) and runs the DiT outside autocast in fp32 (MPS bf16 autocast + no_grad
makes the DiT output NaN).

Batches:

* packed batch (``hojo_jp.train.datasets`` collate, or official ``_compile_batch``):
  the 10 tensors of ``_forward_multimodal_batch`` plus optional ``target_frames`` (used by
  ``drop_truncated_stop``) and ``meta`` (ignored here).
* raw batch ``{"transcript", "wav", "wav_lengths", "ref_wav", "ref_wav_lengths"}``: encoded
  by the frozen VAE / ECAPA inside ``_compile_batch``; ``pad_silence_frames`` appends
  N*1920 zero samples to each target before encoding (stop label lands after the silence).

DDP: the model's ``forward`` must route packed batches to ``_forward_multimodal_batch``
(:func:`enable_packed_forward`, applied by ``model_builder``) or be wrapped in
:class:`HojoTrainForward`; otherwise gradients would not be synchronized.
"""

from __future__ import annotations

import functools
import types
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hojo_jp.train.loss import unwrap_model

HOP = 1920  # 24 kHz / 12.5 Hz
PACKED_KEYS = (
    "input_text_ids",
    "input_audio_bits",
    "text_labels",
    "audio_labels",
    "audio_loss_mask",
    "attention_mask",
    "stop_labels",
    "speech_mask",
    "speaker_linear_mask",
    "speaker_embeddings",
)
_PACKED_FLAG = "_hojo_packed_forward"


def unwrap(model: nn.Module) -> nn.Module:
    """Strip DDP (``module``) and :class:`HojoTrainForward` (``inner``) wrappers."""
    for _ in range(4):
        inner = getattr(model, "module", None)
        if not isinstance(inner, nn.Module):
            inner = getattr(model, "inner", None)
        if not isinstance(inner, nn.Module) or inner is model:
            break
        model = inner
    return model


def bind_dit_conditions(
    model: nn.Module, cfg_strength: float = 0.0, dt: float = 0.0, dit_fp32: bool = True
) -> None:
    """Bind ``cfg_strength`` / ``dt`` to ``audio_diffusion_head._predict`` (idempotent)."""
    head: Any = unwrap(model).audio_diffusion_head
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

    def _predict_fp32(
        x: torch.Tensor, t: torch.Tensor, z: torch.Tensor, cond: torch.Tensor, **kw: Any
    ) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            kw = {
                k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
                for k, v in kw.items()
            }
            out: torch.Tensor = base(x.float(), t.float(), z.float(), cond.float(), **kw)
            return out

    head._predict = _predict_fp32


def enable_packed_forward(model: nn.Module) -> nn.Module:
    """Make ``model(**packed)`` call ``_forward_multimodal_batch`` (DDP-visible forward).

    Instance-level override; the official ``forward`` is kept for every other input.
    Parameter names are unchanged (unlike :class:`HojoTrainForward`, which adds ``inner.``).
    """
    if getattr(model, _PACKED_FLAG, False):
        return model
    official = type(model).forward

    def forward(self: Any, **kwargs: Any) -> Any:
        if "input_text_ids" in kwargs and "input_audio_bits" in kwargs:
            return self._forward_multimodal_batch(**kwargs)
        return official(self, **kwargs)

    setattr(model, "forward", types.MethodType(forward, model))  # noqa: B010
    setattr(model, _PACKED_FLAG, True)
    return model


class HojoTrainForward(nn.Module):
    """Thin wrapper: ``forward(**packed)`` -> ``_forward_multimodal_batch``.

    State-dict keys gain an ``inner.`` prefix; save ``wrapper.inner.state_dict()``.
    Prefer :func:`enable_packed_forward` for the trainer (keeps parameter names).
    """

    def __init__(self, inner: nn.Module, cfg_strength: float = 0.0, dt: float = 0.0) -> None:
        super().__init__()
        self.inner = inner
        bind_dit_conditions(inner, cfg_strength, dt)

    def forward(self, **packed: Any) -> Any:
        inner: Any = self.inner
        return inner._forward_multimodal_batch(**packed)


def _expected_frames_from_wav(wav_lengths: torch.Tensor) -> torch.Tensor:
    return torch.ceil(wav_lengths.float() / HOP).long()


def drop_truncated_stop(packed: dict[str, torch.Tensor], expected_frames: torch.Tensor) -> int:
    """Remove stop=1 from rows whose target was cut by ``max_seq_len``. Returns the count."""
    got = packed["audio_loss_mask"].sum(dim=1)
    expected = expected_frames.to(got.device)
    if got.shape[0] != expected.shape[0]:
        raise ValueError("packed batch dropped rows; cannot align the truncation check")
    truncated = got < expected
    if bool(truncated.any()):
        packed["stop_labels"] = packed["stop_labels"].clone()
        packed["stop_labels"][truncated] = 0
    return int(truncated.sum())


class FlowMatchingStopLoss:
    """LossModule: official FM + stop loss with the distilled-DiT conditions fixed.

    Returns ``{"total", "fm", "stop", "truncated_rows"}``.
    """

    def __init__(
        self,
        cfg_strength: float = 0.0,
        dt: float = 0.0,
        pad_silence_frames: int = 0,
        drop_truncated_stop: bool = True,
        dit_fp32: bool = True,
    ) -> None:
        self.cfg_strength = float(cfg_strength)
        self.dt = float(dt)
        self.pad_silence_frames = int(pad_silence_frames)
        self.drop_truncated_stop = bool(drop_truncated_stop)
        self.dit_fp32 = bool(dit_fp32)
        self._bound_ids: set[int] = set()

    def _ensure_bound(self, model: nn.Module) -> Any:
        inner: Any = unwrap(model)
        if id(inner) not in self._bound_ids:
            bind_dit_conditions(inner, self.cfg_strength, self.dt, self.dit_fp32)
            self._bound_ids.add(id(inner))
        return inner

    def __call__(self, model: nn.Module, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        inner = self._ensure_bound(model)
        n_trunc = 0
        if "transcript" in batch:
            wav, lens = batch["wav"], batch["wav_lengths"]
            if self.pad_silence_frames > 0:
                pad = self.pad_silence_frames * HOP
                wav = torch.nn.functional.pad(wav, (0, pad))
                out_wav = torch.zeros_like(wav)  # zeros right after each utterance
                for i, n in enumerate(lens.tolist()):
                    out_wav[i, : int(n)] = wav[i, : int(n)]
                wav, lens = out_wav, lens + pad
            with torch.no_grad():
                packed = inner._compile_batch(
                    transcript=list(batch["transcript"]),
                    wav=wav,
                    wav_lengths=lens,
                    ref_wav=batch["ref_wav"],
                    ref_wav_lengths=batch["ref_wav_lengths"],
                )
            if self.drop_truncated_stop:
                n_trunc = drop_truncated_stop(packed, _expected_frames_from_wav(lens))
        else:
            packed = {k: batch[k] for k in PACKED_KEYS}
            if self.drop_truncated_stop and "target_frames" in batch:
                n_trunc = drop_truncated_stop(packed, batch["target_frames"])
        out = self._packed_forward(model, packed)
        return {
            "total": out.loss,
            "fm": out.audio_diffusion_loss,
            "stop": out.stop_loss,
            "truncated_rows": torch.tensor(float(n_trunc)),
        }

    @staticmethod
    def _packed_forward(model: nn.Module, packed: dict[str, torch.Tensor]) -> Any:
        core: Any = unwrap_model(model)  # strips DDP only
        if isinstance(core, HojoTrainForward) or getattr(core, _PACKED_FLAG, False):
            return model(**packed)
        if core is not model:
            raise TypeError(
                "under DDP, call enable_packed_forward(model) (or wrap in HojoTrainForward) "
                "so packed batches go through forward()"
            )
        forward_batch: Any = core._forward_multimodal_batch
        return forward_batch(**packed)  # single process: no sync needed

    @staticmethod
    def batch_size(batch: Mapping[str, Any]) -> int:
        if "transcript" in batch:
            return len(batch["transcript"])
        return int(batch["input_text_ids"].shape[0])
