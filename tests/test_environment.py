"""Smoke tests for the core runtime dependencies (CPU only)."""

import pytest


def test_torch_cpu_op() -> None:
    torch = pytest.importorskip("torch")
    assert torch.__version__.split("+")[0] == "2.7.1"
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert torch.allclose(x.sum(dim=1), torch.tensor([3.0, 12.0]))


def test_torchaudio_version() -> None:
    torchaudio = pytest.importorskip("torchaudio")
    assert torchaudio.__version__.split("+")[0] == "2.7.1"


def test_onnxruntime_cpu_provider() -> None:
    ort = pytest.importorskip("onnxruntime")
    assert "CPUExecutionProvider" in ort.get_available_providers()


def test_transformers_and_numpy_versions() -> None:
    transformers = pytest.importorskip("transformers")
    numpy = pytest.importorskip("numpy")
    assert transformers.__version__ == "4.57.3"
    assert numpy.__version__.startswith("1.26.")
