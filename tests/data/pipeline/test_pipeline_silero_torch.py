"""Torch port of Silero VAD v5 (16 kHz) against the chunk-by-chunk onnxruntime loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hojo_jp.data.pipeline.audio import silero_speech_probs
from hojo_jp.data.pipeline.silero_torch import SILERO_16K_PREFIX, SileroVadTorch

SILERO = Path.home() / ".cache" / "hojo_jp" / "models" / "silero_vad.onnx"

# Mixed lengths: several chunks, not a multiple of 512, shorter than one chunk, exactly one
# chunk, and empty.
LENGTHS = (16000 * 3 + 123, 4000, 300, 512, 16000, 0, 1)


def random_weights(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def w(*shape: int, scale: float) -> np.ndarray:
        return (scale * rng.standard_normal(shape)).astype(np.float32)

    out = {
        "stft.forward_basis_buffer": w(258, 1, 256, scale=0.1),
        "decoder.rnn.weight_ih": w(512, 128, scale=0.1),
        "decoder.rnn.weight_hh": w(512, 128, scale=0.1),
        "decoder.rnn.bias_ih": w(512, scale=0.1),
        "decoder.rnn.bias_hh": w(512, scale=0.1),
        "decoder.decoder.2.weight": w(1, 128, 1, scale=0.3),
        "decoder.decoder.2.bias": w(1, scale=0.1),
    }
    for i, (cin, cout) in enumerate([(129, 128), (128, 64), (64, 64), (64, 128)]):
        out[f"encoder.{i}.reparam_conv.weight"] = w(cout, cin, 3, scale=1.0 / np.sqrt(cin * 3))
        out[f"encoder.{i}.reparam_conv.bias"] = w(cout, scale=0.05)
    return out


class TorchStepSession:
    """Same interface as the ORT session (one 576-sample chunk per call), written in torch.

    An independent, unbatched re-statement of the v5 16 kHz graph: it validates the
    batching, context and padding logic of :class:`SileroVadTorch`, not the architecture
    (the real-model test does that).
    """

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.w = {k: torch.from_numpy(v) for k, v in weights.items()}
        cell = torch.nn.LSTMCell(128, 128)
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            getattr(cell, name).data.copy_(self.w[f"decoder.rnn.{name}"])
        self.cell = cell
        self.calls = 0

    @torch.inference_mode()
    def run(self, _outputs: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls += 1
        x = torch.from_numpy(feeds["input"])
        state = torch.from_numpy(feeds["state"])
        assert x.shape[1] == 576
        x = F.pad(x[:, None, :], (0, 64), mode="reflect")
        spec = F.conv1d(x, self.w["stft.forward_basis_buffer"], stride=128)
        h = torch.sqrt(spec[:, :129] ** 2 + spec[:, 129:] ** 2)
        for i, stride in enumerate((1, 2, 2, 1)):
            wt = self.w[f"encoder.{i}.reparam_conv.weight"]
            b = self.w[f"encoder.{i}.reparam_conv.bias"]
            h = torch.relu(F.conv1d(h, wt, b, stride=stride, padding=1))
        hx, cx = self.cell(h[:, :, 0], (state[0], state[1]))
        out = torch.relu(hx[:, :, None])
        out = torch.sigmoid(
            F.conv1d(out, self.w["decoder.decoder.2.weight"], self.w["decoder.decoder.2.bias"])
        )
        prob = out.mean(dim=2)  # [B, 1]
        return [prob.numpy(), torch.stack([hx, cx]).numpy()]


def make_audios(seed: int = 1) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for n in LENGTHS:
        t = np.arange(n) / 16000.0
        env = (np.sin(2 * np.pi * 0.7 * t) > 0).astype(np.float32)
        tone = 0.3 * np.sin(2 * np.pi * 220.0 * t) * env
        out.append((tone + 0.01 * rng.standard_normal(n)).astype(np.float32))
    return out


def assert_probs_close(a: list[np.ndarray], b: list[np.ndarray], atol: float) -> float:
    assert len(a) == len(b)
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape
        assert x.dtype == np.float32
        if x.size:
            worst = max(worst, float(np.max(np.abs(x - y))))
    assert worst <= atol, worst
    return worst


def test_from_tensors_accepts_prefixed_and_plain_names() -> None:
    w = random_weights()
    prefixed = {SILERO_16K_PREFIX + k: v for k, v in w.items()}
    # the 8 kHz branch has the same names under another prefix and must be ignored
    prefixed.update({"If_0_else_branch__Inline_0__" + k: v * 0 for k, v in w.items()})
    a = SileroVadTorch.from_tensors(prefixed)
    b = SileroVadTorch.from_tensors(w)
    audios = make_audios()
    assert_probs_close(a.speech_probs(audios), b.speech_probs(audios), atol=0.0)


def test_from_tensors_rejects_missing_weights() -> None:
    w = random_weights()
    del w["decoder.rnn.weight_hh"]
    with pytest.raises(KeyError):
        SileroVadTorch.from_tensors(w)


@pytest.mark.parametrize("max_chunks", [None, 7])
def test_batched_matches_chunk_by_chunk_reference(max_chunks: int | None) -> None:
    w = random_weights()
    ref = silero_speech_probs(TorchStepSession(w), make_audios())
    kwargs = {} if max_chunks is None else {"max_chunks": max_chunks}
    model = SileroVadTorch.from_tensors(w, **kwargs)
    got = model.speech_probs(make_audios())
    assert [len(p) for p in got] == [int(np.ceil(n / 512)) for n in LENGTHS]
    # measured max |diff| 6e-8 (fp32 summation order: matmul encoder, nn.LSTM vs LSTMCell)
    assert_probs_close(got, ref, atol=1e-5)


def test_accepts_tensors_and_empty_input() -> None:
    model = SileroVadTorch.from_tensors(random_weights())
    audios = make_audios()
    a = model.speech_probs(audios)
    b = model.speech_probs([torch.from_numpy(x) for x in audios])
    assert_probs_close(a, b, atol=0.0)
    assert model.speech_probs([]) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.gpu
def test_cuda_matches_cpu() -> None:
    w = random_weights()
    cpu = SileroVadTorch.from_tensors(w).speech_probs(make_audios())
    gpu = SileroVadTorch.from_tensors(w, device="cuda").speech_probs(make_audios())
    assert_probs_close(gpu, cpu, atol=1e-4)


@pytest.mark.skipif(not SILERO.is_file(), reason="silero_vad.onnx is not cached")
def test_real_model_matches_onnxruntime() -> None:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(SILERO), sess_options=opts, providers=["CPUExecutionProvider"])
    audios = make_audios()
    # speech-like signal with a clear onset, so that probabilities span (0, 1)
    rng = np.random.default_rng(3)
    t = np.arange(16000 * 4) / 16000.0
    voiced = np.sin(2 * np.pi * 140 * t) + 0.5 * np.sin(2 * np.pi * 280 * t)
    voiced *= (np.sin(2 * np.pi * 2.0 * t) > -0.2) * (t > 1.0)
    audios.append((0.2 * voiced + 0.003 * rng.standard_normal(t.size)).astype(np.float32))
    ref = silero_speech_probs(sess, audios)
    model = SileroVadTorch.from_onnx(SILERO)
    got = model.speech_probs(audios)
    # measured max |diff| 4.2e-7 on macOS arm64 (torch 2.7.1, onnxruntime CPU)
    assert_probs_close(got, ref, atol=1e-4)
    assert float(np.max(ref[-1])) > 0.5  # the comparison covers confident speech too
