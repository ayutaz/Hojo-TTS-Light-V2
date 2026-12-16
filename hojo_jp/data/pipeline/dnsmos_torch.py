"""DNSMOS P.835 (``sig_bak_ovr.onnx``) ported to torch, for batched GPU inference.

Why: on Vast.ai only the CPU build of onnxruntime can be installed (``onnxruntime-gpu``
breaks when it shares an environment with the CPU wheel, which a core dependency pulls
in), and DNSMOS was 299 s of a 694 s pipeline run on an RTX 4090 + 32 CPU machine. The
weights are read from the same ONNX file (:func:`onnx_weights.load_onnx_tensors`), so both
backends share one download and one sha256 check.

Graph of ``sig_bak_ovr.onnx`` (opset 12, DNS-Challenge commit 82f1b17), reproduced here:

* input ``input_1`` [N, 144160] (9.01 s at 16 kHz), output ``Identity:0`` [N, 3] =
  raw (SIG, BAK, OVRL) before the polynomial calibration done in ``quality.DnsmosP835``;
* frames: ``x[:, :144000]`` and ``x[:, 160:]`` reshaped to [N, 900, 160] and concatenated
  on the last axis -> [N, 900, 320] (320-sample frames, hop 160);
* STFT as two 1x1 Conv1d (``time2freq/stft-{real,imag}/kernel:0``, (161, 320, 1)), then
  ``log(max(1e-12, sqrt(re^2 + im^2) ** 2)) / 2.3025851`` -> image [N, 1, 900, 161];
* Conv2d 3x3 pad 1 + ReLU: 1->128, 128->64, 64->64, 64->32, MaxPool 2x2, 32->32, MaxPool,
  32->32, MaxPool, 32->64 (pooling floors odd sizes: 900x161 -> 450x80 -> 225x40 -> 112x20);
* global max over (H, W) -> [N, 64]; dense 64->128 ReLU, 128->64 ReLU, 64->3 (``x @ W + b``).

Cost per 9.01 s window (counted from the shapes above): about 39 GFLOP, of which the three
full-resolution convolutions (128->64, 64->64, 64->32 on 900x161) are 37. Peak activation
memory in inference mode is about 110 MB per window (the 128-channel map is 74 MB, the
next 64-channel map 37 MB, both alive while conv2d_1 runs), plus cuDNN workspace.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hojo_jp.data.pipeline.onnx_weights import load_onnx_tensors

__all__ = ["INPUT_SAMPLES", "DnsmosTorch"]

INPUT_SAMPLES = 144_160  # int(9.01 * 16000)
_FRAMES, _HOP = 900, 160
_CONV_CHANNELS = ((1, 128), (128, 64), (64, 64), (64, 32), (32, 32), (32, 32), (32, 64))
_POOL_AFTER = (3, 4, 5)  # MaxPool 2x2 after these convolutions (0-based)
_DENSE = (("dense", 64, 128), ("dense_1", 128, 64), ("dense_3", 64, 3))


def _conv_name(k: int) -> str:
    return "conv2d" if k == 0 else f"conv2d_{k}"


@contextmanager
def _tf32(allowed: bool) -> Iterator[None]:
    """With ``allowed=False`` turn TF32 off for convolutions and matmuls, then restore."""
    if allowed:
        yield
        return
    prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev


class DnsmosTorch(nn.Module):
    """``sig_bak_ovr.onnx`` as a torch module: ``forward(x [N, 144160]) -> raw [N, 3]``.

    ``allow_tf32=False`` (default) keeps true fp32 convolutions on Ampere and later GPUs, the
    precision onnxruntime uses on CPU. TF32 (10-bit mantissa) is faster there but moves the
    scores by an amount not measured yet; turn it on only after checking the difference.
    """

    log_floor: torch.Tensor
    pow_exp: torch.Tensor
    log_div: torch.Tensor

    def __init__(self, *, allow_tf32: bool = False) -> None:
        super().__init__()
        self.allow_tf32 = allow_tf32
        self.stft_real = nn.Conv1d(2 * _HOP, 161, 1, bias=False)
        self.stft_imag = nn.Conv1d(2 * _HOP, 161, 1, bias=False)
        self.convs = nn.ModuleList(nn.Conv2d(i, o, 3, padding=1) for i, o in _CONV_CHANNELS)
        self.dense = nn.ModuleList(nn.Linear(i, o) for _, i, o in _DENSE)
        self.register_buffer("log_floor", torch.tensor(1e-12))
        self.register_buffer("pow_exp", torch.tensor(2.0))
        self.register_buffer("log_div", torch.tensor(2.3025851))

    # -- construction --------------------------------------------------------
    @classmethod
    def from_tensors(
        cls, tensors: Mapping[str, np.ndarray], *, allow_tf32: bool = False
    ) -> DnsmosTorch:
        """Build from the initializer / Constant tensors of ``sig_bak_ovr.onnx`` by name."""

        def get(name: str) -> torch.Tensor:
            if name not in tensors:
                raise KeyError(f"DNSMOS weight {name!r} missing")
            return torch.from_numpy(np.array(tensors[name], dtype=np.float32, copy=True))

        m = cls(allow_tf32=allow_tf32)
        with torch.no_grad():
            m.stft_real.weight.copy_(get("time2freq/stft-real/kernel:0"))
            m.stft_imag.weight.copy_(get("time2freq/stft-imag/kernel:0"))
            for k, conv in enumerate(m.convs):
                conv.weight.copy_(get(f"{_conv_name(k)}/kernel:0"))
                assert conv.bias is not None
                conv.bias.copy_(get(f"{_conv_name(k)}/bias:0"))
            for (name, _i, _o), lin in zip(_DENSE, m.dense, strict=True):
                prefix = f"mos_estimator_logpow/{name}"
                lin.weight.copy_(get(f"{prefix}/MatMul/ReadVariableOp/resource:0").T)
                lin.bias.copy_(get(f"{prefix}/BiasAdd/ReadVariableOp/resource:0"))
            m.log_floor.copy_(get("mos_estimator_logpow/Maximum/x:0").reshape(()))
            m.pow_exp.copy_(get("mos_estimator_logpow/pow/y:0").reshape(()))
            m.log_div.copy_(get("mos_estimator_logpow/truediv/y:0").reshape(()))
        return m.eval()

    @classmethod
    def from_onnx(
        cls, path: str | Path, device: str | torch.device = "cpu", *, allow_tf32: bool = False
    ) -> DnsmosTorch:
        return cls.from_tensors(load_onnx_tensors(path), allow_tf32=allow_tf32).to(device)

    @property
    def device(self) -> torch.device:
        return self.stft_real.weight.device

    # -- inference -------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != INPUT_SAMPLES:
            raise ValueError(f"DNSMOS expects [N, {INPUT_SAMPLES}] input, got {tuple(x.shape)}")
        with _tf32(self.allow_tf32):
            n = x.shape[0]
            a = x[:, : _FRAMES * _HOP].reshape(n, _FRAMES, _HOP)
            b = x[:, _HOP:].reshape(n, _FRAMES, _HOP)
            frames = torch.cat([a, b], dim=2).transpose(1, 2)  # [N, 320, 900]
            re = self.stft_real(frames)
            im = self.stft_imag(frames)  # [N, 161, 900]
            mag = torch.sqrt(re * re + im * im)
            p = torch.maximum(self.log_floor, torch.pow(mag, self.pow_exp))
            h = (torch.log(p) / self.log_div).transpose(1, 2).unsqueeze(1)  # [N, 1, 900, 161]
            for k, conv in enumerate(self.convs):
                h = F.relu(conv(h))
                if k in _POOL_AFTER:
                    h = F.max_pool2d(h, 2, 2)
            h = h.amax(dim=(2, 3))  # [N, 64]
            h = F.relu(self.dense[0](h))
            h = F.relu(self.dense[1](h))
            out: torch.Tensor = self.dense[2](h)
            return out

    def run(self, batch: np.ndarray | torch.Tensor, batch_size: int | None = None) -> np.ndarray:
        """Raw scores [N, 3] (float32 numpy), ``batch_size`` windows per forward pass."""
        x = torch.as_tensor(batch, dtype=torch.float32)
        if x.ndim != 2 or x.shape[1] != INPUT_SAMPLES:
            raise ValueError(f"DNSMOS expects [N, {INPUT_SAMPLES}] input, got {tuple(x.shape)}")
        n = int(x.shape[0])
        if n == 0:
            return np.zeros((0, 3), dtype=np.float32)
        step = n if batch_size is None else max(1, int(batch_size))
        dev = self.device
        outs = []
        with torch.inference_mode():
            for i in range(0, n, step):
                chunk = x[i : i + step].to(dev, non_blocking=True)
                outs.append(self(chunk).float().cpu())
        return torch.cat(outs).numpy()
