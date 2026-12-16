"""Silero VAD v5 (16 kHz branch) in torch, batched over utterances *and* chunks.

The onnxruntime path (:func:`hojo_jp.data.pipeline.audio.silero_speech_probs`) calls the
whole model once per 32 ms chunk, carrying the LSTM state. Only the LSTM depends on that
state: the STFT and the convolutional encoder see one 576-sample window (64 samples of
context + 512 new samples) at a time. So this port

1. cuts every utterance into its windows and runs the encoder on all of them at once
   (``max_chunks`` windows per call, to bound memory);
2. runs ``nn.LSTM`` over the chunk axis, one sequence per utterance (cuDNN on CUDA);
3. applies the decoder (ReLU, 1x1 conv, sigmoid) to every step.

Weights come from the same ``silero_vad.onnx`` file as the ORT path (read with
:func:`hojo_jp.data.pipeline.onnx_weights.load_onnx_tensors`, no ``onnx`` dependency). The
ONNX graph holds both sample-rate branches under a top-level ``If``; the 16 kHz one is the
``then`` branch (``stft.forward_basis_buffer`` of shape (258, 1, 256); the 8 kHz branch has
(130, 1, 128)).

Architecture (silero-vad v5.1.2, ``VADRNNJIT`` 16 kHz):

* STFT: reflect-pad 64 samples on the right, ``conv1d(basis, stride=128)`` -> 4 frames,
  magnitude of 129 bins.
* encoder: 4 x (Conv1d k3 p1 + ReLU): 129->128 s1, 128->64 s2, 64->64 s2, 64->128 s1,
  which leaves one frame of 128 features.
* decoder: ``LSTMCell(128, 128)`` (torch gate order i, f, g, o) -> ReLU -> Conv1d(128, 1, 1)
  -> sigmoid -> mean over the (single) frame.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from hojo_jp.data.pipeline.onnx_weights import load_onnx_tensors

__all__ = ["SILERO_16K_PREFIX", "SileroVadTorch"]

SILERO_16K_PREFIX = "If_0_then_branch__Inline_0__"

CHUNK = 512
CONTEXT = 64
WINDOW = CHUNK + CONTEXT
_HIDDEN = 128
_ENCODER_STRIDES = (1, 2, 2, 1)

_LSTM_PARAMS = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
_KEYS = (
    "stft.forward_basis_buffer",
    *(f"encoder.{i}.reparam_conv.{p}" for i in range(4) for p in ("weight", "bias")),
    "decoder.rnn.weight_ih",
    "decoder.rnn.weight_hh",
    "decoder.rnn.bias_ih",
    "decoder.rnn.bias_hh",
    "decoder.decoder.2.weight",
    "decoder.decoder.2.bias",
)


def _select_16k(tensors: Mapping[str, np.ndarray | Tensor]) -> dict[str, Tensor]:
    """Weights by their PyTorch name: prefixed ONNX names (16 kHz branch) or plain names."""
    out: dict[str, Tensor] = {}
    for key in _KEYS:
        if SILERO_16K_PREFIX + key in tensors:
            value = tensors[SILERO_16K_PREFIX + key]
        elif key in tensors:
            value = tensors[key]
        else:
            raise KeyError(f"silero weights: {key!r} not found")
        t = value if isinstance(value, Tensor) else torch.from_numpy(np.array(value))
        out[key] = t.detach().to(torch.float32).clone()
    basis = out["stft.forward_basis_buffer"]
    if tuple(basis.shape) != (258, 1, 256):
        raise ValueError(f"not the 16 kHz branch: stft basis shape {tuple(basis.shape)}")
    return out


def _conv3_as_matmul(h: Tensor, weight: Tensor, bias: Tensor, stride: int) -> Tensor:
    """Conv1d (kernel 3, padding 1) on channels-last ``h`` [N, T, C] as one matmul.

    The encoder's time axis is only 4 -> 4 -> 2 -> 1 -> 1 frames long, where ``F.conv1d`` on
    CPU spends its time in per-call overhead: measured on an M4 Max with 8k windows, the
    four convs took 465 ms and this im2col form 4.7 ms (max |diff| 6e-6 on random input).
    """
    cols = F.pad(h, (0, 0, 1, 1)).unfold(1, 3, stride)  # [N, T_out, C, 3]
    flat = cols.reshape(cols.shape[0], cols.shape[1], -1)
    return flat @ weight.reshape(weight.shape[0], -1).T + bias


class SileroVadTorch(nn.Module):
    """Silero VAD v5 at 16 kHz; :meth:`speech_probs` matches ``silero_speech_probs``."""

    basis: Tensor
    out_w: Tensor
    out_b: Tensor

    def __init__(
        self,
        weights: Mapping[str, np.ndarray | Tensor],
        device: str | torch.device = "cpu",
        *,
        max_chunks: int = 32768,
    ) -> None:
        super().__init__()
        w = _select_16k(weights)
        self.max_chunks = max(1, int(max_chunks))
        self.register_buffer("basis", w["stft.forward_basis_buffer"])
        self.enc_w = nn.ParameterList(
            nn.Parameter(w[f"encoder.{i}.reparam_conv.weight"], requires_grad=False)
            for i in range(4)
        )
        self.enc_b = nn.ParameterList(
            nn.Parameter(w[f"encoder.{i}.reparam_conv.bias"], requires_grad=False) for i in range(4)
        )
        self.lstm = nn.LSTM(_HIDDEN, _HIDDEN, batch_first=True)
        self.lstm.load_state_dict({f"{name}_l0": w[f"decoder.rnn.{name}"] for name in _LSTM_PARAMS})
        self.lstm.requires_grad_(False)
        self.register_buffer("out_w", w["decoder.decoder.2.weight"].reshape(1, _HIDDEN))
        self.register_buffer("out_b", w["decoder.decoder.2.bias"].reshape(1))
        self.eval()
        self.to(torch.device(device))

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, np.ndarray | Tensor],
        device: str | torch.device = "cpu",
        **kwargs: int,
    ) -> SileroVadTorch:
        return cls(tensors, device, **kwargs)

    @classmethod
    def from_onnx(
        cls, path: str | Path, device: str | torch.device = "cpu", **kwargs: int
    ) -> SileroVadTorch:
        """Load the 16 kHz weights from ``silero_vad.onnx`` (v5.1.2)."""
        return cls(load_onnx_tensors(path), device, **kwargs)

    @property
    def device(self) -> torch.device:
        return self.basis.device

    def encode(self, windows: Tensor) -> Tensor:
        """[N, 576] windows (context + chunk) -> [N, 128] encoder features."""
        x = F.pad(windows[:, None, :], (0, CONTEXT), mode="reflect")
        spec = F.conv1d(x, self.basis, stride=128)
        n_bins = spec.shape[1] // 2
        re, im = spec[:, :n_bins], spec[:, n_bins:]
        h = torch.sqrt(re * re + im * im).transpose(1, 2)  # [N, 4 frames, 129]
        for w, b, stride in zip(self.enc_w, self.enc_b, _ENCODER_STRIDES, strict=True):
            h = torch.relu(_conv3_as_matmul(h, w, b, stride))
        return h[:, 0, :]

    def _windows(self, audio: Tensor, n_chunks: int) -> Tensor:
        """[n_chunks, 576]: 64 zeros of initial context, the signal, zeros to a full chunk."""
        padded = audio.new_zeros(CONTEXT + n_chunks * CHUNK)
        padded[CONTEXT : CONTEXT + audio.numel()] = audio
        return padded.unfold(0, WINDOW, CHUNK)

    def _group_probs(self, audios: Sequence[Tensor], n_chunks: Sequence[int]) -> Tensor:
        """Probabilities [B, max chunks] for utterances that fit in one encoder call."""
        windows = torch.cat([self._windows(a, n) for a, n in zip(audios, n_chunks, strict=True)])
        feats = self.encode(windows)
        longest = max(n_chunks)
        seq = feats.new_zeros(len(audios), longest, _HIDDEN)
        mask = (
            torch.arange(longest, device=feats.device)[None, :]
            < torch.tensor(n_chunks, device=feats.device)[:, None]
        )
        seq[mask] = feats
        # Zero padding after the end of a sequence does not change its earlier outputs.
        hidden, _ = self.lstm(seq)
        logits = torch.relu(hidden) @ self.out_w.T + self.out_b
        return torch.sigmoid(logits[:, :, 0])

    @torch.inference_mode()
    def speech_probs(self, audios_16k: Sequence[np.ndarray | Tensor]) -> list[np.ndarray]:
        """Per-32 ms speech probabilities (float32, ``ceil(len / 512)`` each)."""
        if not audios_16k:
            return []
        dev = self.device
        tensors = [
            (a if isinstance(a, Tensor) else torch.from_numpy(np.asarray(a)))
            .reshape(-1)
            .to(device=dev, dtype=torch.float32)
            for a in audios_16k
        ]
        n_chunks = [math.ceil(t.numel() / CHUNK) for t in tensors]
        out: list[np.ndarray] = [np.zeros(0, dtype=np.float32) for _ in tensors]
        # Sort by length so that each group's LSTM pads little; groups hold <= max_chunks
        # windows (one utterance longer than that forms its own group).
        order = sorted(
            (i for i in range(len(tensors)) if n_chunks[i] > 0), key=n_chunks.__getitem__
        )
        group: list[int] = []
        total = 0
        for i in [*order, -1]:
            if i >= 0 and (not group or total + n_chunks[i] <= self.max_chunks):
                group.append(i)
                total += n_chunks[i]
                continue
            if group:
                probs = self._group_probs([tensors[j] for j in group], [n_chunks[j] for j in group])
                host = probs.float().cpu().numpy()
                for row, j in enumerate(group):
                    out[j] = np.ascontiguousarray(host[row, : n_chunks[j]], dtype=np.float32)
            if i >= 0:
                group, total = [i], n_chunks[i]
        return out
