"""Tests for hojo_jp.eval.adapters (dummy synthesizer, lazy imports, spec resolution)."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hojo_jp.eval.synth import SHORTCUTS, collect_audio, load_synthesizer

ROOT = Path(__file__).resolve().parents[2]


# -- dummy ---------------------------------------------------------------------------------


def test_dummy_length_is_proportional_to_characters() -> None:
    synth = load_synthesizer("dummy", {"sample_rate": 16000, "seconds_per_char": 0.1})
    short = collect_audio(synth("あいう"))
    long = collect_audio(synth("あいうあいう"))
    assert short.size == int(round(0.3 * 16000))
    assert long.size == 2 * short.size
    assert short.dtype == np.float32
    assert np.abs(short).max() <= 1.0


def test_dummy_is_deterministic() -> None:
    synth = load_synthesizer("dummy")
    a = collect_audio(synth("テスト", seed=1))
    b = collect_audio(synth("テスト", seed=1))
    np.testing.assert_array_equal(a, b)


def test_dummy_streaming_chunks_concatenate_to_the_full_waveform() -> None:
    full = collect_audio(load_synthesizer("dummy")("今日は晴れです"))
    stream_synth = load_synthesizer("dummy", {"streaming": True, "chunk_s": 0.08})
    out = stream_synth("今日は晴れです")
    assert not isinstance(out, np.ndarray)
    chunks = list(out)
    assert len(chunks) > 1
    np.testing.assert_array_equal(np.concatenate(chunks), full)


def test_dummy_can_simulate_failures() -> None:
    synth = load_synthesizer("dummy", {"fail_on": "NG"})
    with pytest.raises(RuntimeError):
        collect_audio(synth("これはNGです"))


def test_dummy_ignores_whitespace_for_length() -> None:
    synth = load_synthesizer("dummy")
    assert collect_audio(synth("あ い")).size == collect_audio(synth("あい")).size


# -- spec resolution -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["dummy", "hojo_torch", "hojo_onnx"])
def test_shortcut_targets_exist_and_are_callable(name: str) -> None:
    module_name, _, attr = SHORTCUTS[name].partition(":")
    module = importlib.import_module(module_name)
    assert callable(getattr(module, attr))


def test_adapter_modules_import_without_heavy_dependencies() -> None:
    """Importing adapters must not pull torch / onnxruntime / upstream code (CI-safe)."""
    code = (
        "import sys\n"
        "import hojo_jp.eval.synth, hojo_jp.eval.perf\n"
        "import hojo_jp.eval.adapters.dummy, hojo_jp.eval.adapters.hojo_torch\n"
        "import hojo_jp.eval.adapters.hojo_onnx\n"
        "heavy = [m for m in ('torch', 'onnxruntime', 'model', 'utils.infer_qwtts_rvq', 'cpu')"
        " if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["hojo_torch", "hojo_onnx"])
def test_hojo_factories_fail_fast_on_missing_model_dir(name: str, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_synthesizer(name, {"model_dir": str(tmp_path / "nope")})


def test_hojo_torch_rejects_unknown_backend(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="backend"):
        load_synthesizer("hojo_torch", {"model_dir": str(tmp_path), "backend": "warp"})


def test_hojo_onnx_rejects_unsupported_diffusion_steps(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="diffusion_steps"):
        load_synthesizer("hojo_onnx", {"model_dir": str(tmp_path), "diffusion_steps": 4})
