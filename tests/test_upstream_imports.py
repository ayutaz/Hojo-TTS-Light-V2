"""Check that lightweight upstream modules import without CUDA or model weights.

A module is skipped (not failed) only when it needs an optional dependency that is
intentionally not part of the core install (e.g. NeMo text normalization, flash-attn).
"""

import importlib

import pytest

# Optional / heavy dependencies that are not in the core dependency set.
OPTIONAL_DEPS = {
    "datasets",
    "einops",
    "flash_attn",
    "lingua",
    "matplotlib",
    "nemo_text_processing",
    "regex",
    "torchtune",
    "unidecode",
    "vector_quantize_pytorch",
    "vllm",
}

UPSTREAM_MODULES = [
    "utils.metrics",
    "model.chunk_timing",
    "model.modeling.configuration",
    "model.modeling.segments",
    "model.tts.core.constants",
    "model.tts.core.tokenization",
    "model.tts.utils.configuration",
    "model.tts.data.text_normalization",
    "model.engine",
]


@pytest.mark.parametrize("name", UPSTREAM_MODULES)
def test_upstream_module_imports(name: str) -> None:
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as exc:
        missing = (exc.name or "").split(".")[0]
        if missing in OPTIONAL_DEPS:
            pytest.skip(f"{name} needs optional dependency {missing!r}")
        raise


def test_metrics_distribution() -> None:
    metrics = importlib.import_module("utils.metrics")
    out = metrics.distribution([1.0, 2.0, 3.0], "lat", "_ms")
    assert out["lat_mean_ms"] == pytest.approx(2.0)
    assert out["lat_p50_ms"] == pytest.approx(2.0)
    empty = metrics.distribution([], "lat")
    assert empty == {"lat_mean": None, "lat_p50": None, "lat_p95": None}
