"""Tests of the torch port of DNSMOS P.835 (hojo_jp.data.pipeline.dnsmos_torch).

The structural tests use random weights and need nothing on disk. The numerical tests
compare against onnxruntime on the real ``sig_bak_ovr.onnx`` and are skipped unless the
file is already in the default model directory (no download here).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from hojo_jp.data.pipeline import quality as q
from hojo_jp.data.pipeline import runtime
from hojo_jp.data.pipeline.dnsmos_torch import INPUT_SAMPLES, DnsmosTorch
from hojo_jp.data.pipeline.quality import (
    DNSMOS_INPUT_LENGTH,
    DNSMOS_SAMPLE_RATE,
    DnsmosP835,
    select_dnsmos_backend,
)

FS = DNSMOS_SAMPLE_RATE
_REAL_MODEL = Path("~/.cache/hojo_jp/models/dnsmos/sig_bak_ovr.onnx").expanduser()
needs_model = pytest.mark.skipif(not _REAL_MODEL.is_file(), reason="DNSMOS ONNX not downloaded")


def random_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights with the names and shapes of sig_bak_ovr.onnx."""
    rng = np.random.default_rng(seed)

    def w(*shape: int, scale: float = 0.05) -> np.ndarray:
        return (scale * rng.standard_normal(shape)).astype(np.float32)

    t: dict[str, np.ndarray] = {
        "time2freq/stft-real/kernel:0": w(161, 320, 1),
        "time2freq/stft-imag/kernel:0": w(161, 320, 1),
        "mos_estimator_logpow/Maximum/x:0": np.asarray(1e-12, np.float32),
        "mos_estimator_logpow/pow/y:0": np.asarray(2.0, np.float32),
        "mos_estimator_logpow/truediv/y:0": np.asarray(2.3025851, np.float32),
    }
    chans = [(1, 128), (128, 64), (64, 64), (64, 32), (32, 32), (32, 32), (32, 64)]
    for k, (ci, co) in enumerate(chans):
        name = "conv2d" if k == 0 else f"conv2d_{k}"
        t[f"{name}/kernel:0"] = w(co, ci, 3, 3)
        t[f"{name}/bias:0"] = w(co)
    for name, (i, o) in {"dense": (64, 128), "dense_1": (128, 64), "dense_3": (64, 3)}.items():
        t[f"mos_estimator_logpow/{name}/MatMul/ReadVariableOp/resource:0"] = w(i, o)
        t[f"mos_estimator_logpow/{name}/BiasAdd/ReadVariableOp/resource:0"] = w(o)
    return t


def waves(n: int, seed: int = 0, amp: float = 0.1) -> np.ndarray:
    return (amp * np.random.default_rng(seed).standard_normal((n, INPUT_SAMPLES))).astype(
        np.float32
    )


# ---------------------------------------------------------------------------
# Structure (random weights)
# ---------------------------------------------------------------------------


def test_input_samples_is_the_dnsmos_window() -> None:
    assert INPUT_SAMPLES == int(DNSMOS_INPUT_LENGTH * FS) == 144_160


def test_forward_shape_and_batch_independence() -> None:
    model = DnsmosTorch.from_tensors(random_tensors())
    x = torch.from_numpy(waves(3))
    with torch.inference_mode():
        out = model(x)
        single = torch.cat([model(x[i : i + 1]) for i in range(3)])
    assert out.shape == (3, 3) and out.dtype == torch.float32
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, single, atol=1e-5, rtol=1e-5)


def test_run_splits_into_batches_and_returns_numpy() -> None:
    model = DnsmosTorch.from_tensors(random_tensors())
    x = waves(5, seed=1)
    calls: list[int] = []
    model.register_forward_pre_hook(lambda _m, args: calls.append(int(args[0].shape[0])))
    out = model.run(x, batch_size=2)
    assert isinstance(out, np.ndarray) and out.shape == (5, 3) and out.dtype == np.float32
    assert calls == [2, 2, 1]
    with torch.inference_mode():
        full = model(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(out, full, atol=1e-5, rtol=1e-5)
    assert model.run(np.zeros((0, INPUT_SAMPLES), np.float32)).shape == (0, 3)


def test_wrong_input_length_is_refused() -> None:
    model = DnsmosTorch.from_tensors(random_tensors())
    with pytest.raises(ValueError, match="144160"):
        model.run(np.zeros((1, INPUT_SAMPLES - 1), np.float32))


def test_missing_weight_is_refused() -> None:
    t = random_tensors()
    del t["conv2d_3/bias:0"]
    with pytest.raises(KeyError, match="conv2d_3/bias:0"):
        DnsmosTorch.from_tensors(t)


@pytest.mark.parametrize("allow", [False, True])
def test_tf32_flags_are_off_only_during_forward(allow: bool) -> None:
    model = DnsmosTorch.from_tensors(random_tensors(), allow_tf32=allow)
    seen: list[tuple[bool, bool]] = []
    model.register_forward_hook(
        lambda *_: seen.append(
            (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        )
    )
    prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    try:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        model.run(waves(1))
        assert seen == [(True, True)] if allow else [(False, False)]
        assert (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32) == (
            True,
            True,
        )
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev


# ---------------------------------------------------------------------------
# Batched scoring (fake session: output depends only on the window's content)
# ---------------------------------------------------------------------------


class ContentSession:
    """Fake session whose raw scores are a function of each window, so batching is moot."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def run(self, output_names: Any, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = input_feed["input_1"]
        assert x.dtype == np.float32 and x.shape[1] == INPUT_SAMPLES
        self.batch_sizes.append(int(x.shape[0]))
        a = np.abs(x.astype(np.float64))
        return [np.stack([2 + a.mean(1), 3 + a.max(1), 1 + 10 * x[:, 0]], axis=1)]


def mixed_audios() -> list[np.ndarray]:
    rng = np.random.default_rng(3)
    return [
        (0.1 * rng.standard_normal(int(2.5 * FS))).astype(np.float32),  # doubled to 10 s
        (0.05 * rng.standard_normal(20 * FS)).astype(np.float32),  # 11 hops, 7 scored
        (0.2 * rng.standard_normal(INPUT_SAMPLES)).astype(np.float32),  # exactly one window
        (1e-6 * rng.standard_normal(4 * FS)).astype(np.float32),  # near silence
        (0.1 * rng.standard_normal(12 * FS + 37)).astype(np.float32),
    ]


def test_score_16k_batch_matches_one_by_one_with_fake_session() -> None:
    audios = mixed_audios()
    single = [DnsmosP835(ContentSession()).score_16k(a) for a in audios]
    sess = ContentSession()
    batched = DnsmosP835(sess, batch_size=4).score_16k_batch(audios)
    assert batched == single
    assert all(1 <= b <= 4 for b in sess.batch_sizes)
    assert sum(sess.batch_sizes) == sum(r.num_segments for r in single)
    assert DnsmosP835(ContentSession()).score_16k_batch([]) == []


def test_score_16k_batch_rejects_empty_waveform() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        DnsmosP835(ContentSession()).score_16k_batch([np.ones(FS, np.float32), np.zeros(0)])


def test_dnsmos_p835_accepts_torch_model() -> None:
    model = DnsmosTorch.from_tensors(random_tensors())
    audios = mixed_audios()[:3]
    res = DnsmosP835(model, batch_size=3).score_16k_batch(audios)
    assert [r.num_segments for r in res] == [1, 7, 1]
    for r in res:
        assert all(np.isfinite([r.sig, r.bak, r.ovrl, r.sig_raw, r.bak_raw, r.ovrl_raw]))


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def test_backend_auto_follows_the_resolved_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_dnsmos_backend("auto", "auto") == "onnxruntime"
    assert select_dnsmos_backend("auto", "cpu") == "onnxruntime"
    assert select_dnsmos_backend("torch", "auto") == "torch"
    assert select_dnsmos_backend("onnxruntime", "cuda") == "onnxruntime"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_dnsmos_backend("auto", "auto") == "torch"
    assert select_dnsmos_backend("auto", "cuda") == "torch"
    assert select_dnsmos_backend("auto", "cpu") == "onnxruntime"
    with pytest.raises(ValueError, match="backend"):
        select_dnsmos_backend("tensorrt", "auto")


def test_from_path_auto_with_cuda_builds_torch_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "sig_bak_ovr.onnx"
    path.write_bytes(b"x")
    seen: dict[str, Any] = {}

    def fake_from_onnx(
        cls: type[DnsmosTorch], p: Path, device: Any = "cpu", *, allow_tf32: bool = False
    ) -> DnsmosTorch:
        seen.update(path=Path(p), device=torch.device(device), allow_tf32=allow_tf32)
        return DnsmosTorch.from_tensors(random_tensors())

    def no_ort(*a: Any, **k: Any) -> Any:
        raise AssertionError("onnxruntime must not be used")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(DnsmosTorch, "from_onnx", classmethod(fake_from_onnx))
    monkeypatch.setattr(q, "_ort_session", no_ort)
    model = DnsmosP835.from_path(path, device="auto", batch_size=8, allow_tf32=True)
    assert isinstance(model.session, DnsmosTorch) and model.batch_size == 8
    assert seen == {"path": path, "device": torch.device("cuda"), "allow_tf32": True}


def test_from_path_auto_without_cuda_uses_onnxruntime_with_runtime_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import onnxruntime as ort

    path = tmp_path / "sig_bak_ovr.onnx"
    path.write_bytes(b"x")
    made: list[tuple[int, list[str]]] = []

    class FakeInferenceSession:
        def __init__(self, p: str, sess_options: Any, providers: list[str]) -> None:
            made.append((sess_options.intra_op_num_threads, providers))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(ort, "InferenceSession", FakeInferenceSession)
    monkeypatch.setattr(q, "_available_ort_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(runtime, "_CPU_THREADS", 6)
    m = DnsmosP835.from_path(path, device="auto", num_threads=0)
    assert not isinstance(m.session, DnsmosTorch)
    DnsmosP835.from_path(path, device="auto", num_threads=3)
    monkeypatch.setattr(runtime, "_CPU_THREADS", None)
    DnsmosP835.from_path(path, device="cpu", num_threads=0)
    assert made == [
        (6, ["CPUExecutionProvider"]),
        (3, ["CPUExecutionProvider"]),
        (0, ["CPUExecutionProvider"]),  # 0 = onnxruntime default
    ]


# ---------------------------------------------------------------------------
# Real model: torch (CPU) vs onnxruntime (CPU)
# ---------------------------------------------------------------------------


def real_audios() -> list[np.ndarray]:
    rng = np.random.default_rng(11)
    t = np.arange(14 * FS) / FS
    voiced = 0.3 * np.sin(2 * np.pi * 140 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) ** 2
    return [
        (0.2 * rng.standard_normal(int(2.7 * FS))).astype(np.float32),  # short, doubled
        (voiced + 0.01 * rng.standard_normal(t.size)).astype(np.float32),  # 14 s, 6 hops
        (0.05 * rng.standard_normal(25 * FS)).astype(np.float32),  # long, many windows
        (1e-7 * rng.standard_normal(5 * FS)).astype(np.float32),  # near silence
        np.full(10 * FS, 1e-9, np.float32),  # constant (log floor 1e-12)
    ]


@needs_model
def test_torch_raw_output_matches_onnxruntime() -> None:
    ort_model = DnsmosP835.from_path(_REAL_MODEL, device="cpu", backend="onnxruntime")
    torch_model = DnsmosTorch.from_onnx(_REAL_MODEL, "cpu")
    rng = np.random.default_rng(5)
    batch = np.concatenate(
        [
            waves(3, seed=2, amp=0.1),
            (1e-7 * rng.standard_normal((1, INPUT_SAMPLES))).astype(np.float32),
            np.zeros((1, INPUT_SAMPLES), np.float32),
        ]
    )
    sess = ort_model.session
    assert not isinstance(sess, DnsmosTorch)
    ref = np.asarray(sess.run(None, {"input_1": batch})[0])
    got = torch_model.run(batch, batch_size=2)
    # Measured on an M4 Max (torch 2.7.1 CPU vs onnxruntime 1.23.2 CPU): max |diff| 7.2e-7 here,
    # 2.4e-6 over 32 windows from 1e-7 to 0.3 amplitude (raw scores 0.97-3.89); MPS 3.1e-6.
    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=0)


@needs_model
def test_torch_and_onnxruntime_scores_agree_on_real_audio() -> None:
    audios = real_audios()
    ort_model = DnsmosP835.from_path(_REAL_MODEL, device="cpu", backend="onnxruntime")
    torch_model = DnsmosP835.from_path(_REAL_MODEL, device="cpu", backend="torch", batch_size=4)
    assert isinstance(torch_model.session, DnsmosTorch)
    ref = [ort_model.score_16k(a) for a in audios]
    got = torch_model.score_16k_batch(audios)
    batched_ort = DnsmosP835(ort_model.session, batch_size=3).score_16k_batch(audios)
    # Measured max |diff| torch vs onnxruntime over these clips: 1.2e-6 (M4 Max CPU).
    for r, g, b in zip(ref, got, batched_ort, strict=True):
        assert (g.num_hops, g.num_segments) == (r.num_hops, r.num_segments)
        for field in ("sig", "bak", "ovrl", "sig_raw", "bak_raw", "ovrl_raw"):
            assert getattr(g, field) == pytest.approx(getattr(r, field), abs=1e-4), field
            assert getattr(b, field) == pytest.approx(getattr(r, field), abs=1e-5), field
        assert 1.0 <= g.ovrl <= 5.0
