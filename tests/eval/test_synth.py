"""Tests for hojo_jp.eval.synth (Synthesizer protocol, spec loading, chunk collection)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from hojo_jp.eval.synth import SHORTCUTS, Synthesizer, collect_audio, load_synthesizer


class _Fake:
    def __init__(self, sample_rate: int = 8000, gain: float = 1.0) -> None:
        self.sample_rate = sample_rate
        self.gain = gain

    def __call__(
        self,
        text: str,
        *,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        return np.full(len(text), self.gain, dtype=np.float32)


def make_fake(**options: Any) -> _Fake:
    return _Fake(**options)


def make_broken() -> object:
    return object()


# -- collect_audio -----------------------------------------------------------------------


def test_collect_audio_passes_through_a_single_array_as_float32_mono() -> None:
    wav = np.arange(5, dtype=np.float64)
    out = collect_audio(wav)
    assert out.dtype == np.float32
    assert out.ndim == 1
    np.testing.assert_allclose(out, wav)


def test_collect_audio_concatenates_chunks_from_a_list() -> None:
    out = collect_audio([np.ones(3, dtype=np.float32), np.zeros(2, dtype=np.float32)])
    np.testing.assert_array_equal(out, [1, 1, 1, 0, 0])


def test_collect_audio_consumes_a_generator_and_flattens_1xn_chunks() -> None:
    def gen() -> Iterator[np.ndarray]:
        yield np.ones((1, 4), dtype=np.float32)
        yield np.full((1, 2), 2.0, dtype=np.float32)

    out = collect_audio(gen())
    np.testing.assert_array_equal(out, [1, 1, 1, 1, 2, 2])


def test_collect_audio_flattens_a_1xn_array() -> None:
    out = collect_audio(np.ones((1, 6), dtype=np.float32))
    assert out.shape == (6,)


def test_collect_audio_of_empty_iterable_is_empty_float32() -> None:
    out = collect_audio(iter([]))
    assert out.shape == (0,)
    assert out.dtype == np.float32


def test_collect_audio_skips_empty_chunks() -> None:
    out = collect_audio([np.zeros(0, dtype=np.float32), np.ones(2, dtype=np.float32)])
    np.testing.assert_array_equal(out, [1, 1])


# -- load_synthesizer --------------------------------------------------------------------


def test_shortcuts_cover_the_three_adapters() -> None:
    assert set(SHORTCUTS) >= {"dummy", "hojo_torch", "hojo_onnx"}
    for spec in SHORTCUTS.values():
        assert ":" in spec


def test_load_synthesizer_resolves_full_spec_with_options() -> None:
    synth = load_synthesizer("tests.eval.test_synth:make_fake", {"sample_rate": 16000, "gain": 0.5})
    assert synth.sample_rate == 16000
    np.testing.assert_array_equal(collect_audio(synth("abc")), [0.5, 0.5, 0.5])


def test_load_synthesizer_without_options_calls_factory_with_no_kwargs() -> None:
    synth = load_synthesizer("tests.eval.test_synth:make_fake")
    assert synth.sample_rate == 8000


def test_load_synthesizer_resolves_dummy_shortcut() -> None:
    synth = load_synthesizer("dummy", {"sample_rate": 22050})
    assert synth.sample_rate == 22050
    wav = collect_audio(synth("こんにちは"))
    assert wav.dtype == np.float32 and wav.size > 0


def test_loaded_synthesizer_satisfies_protocol() -> None:
    synth = load_synthesizer("dummy")
    assert isinstance(synth, Synthesizer)


def test_load_synthesizer_rejects_spec_without_colon() -> None:
    with pytest.raises(ValueError, match="package.module:factory"):
        load_synthesizer("tests.eval.test_synth.make_fake")


def test_load_synthesizer_reports_missing_module() -> None:
    with pytest.raises(ImportError):
        load_synthesizer("no_such_pkg_xyz.mod:factory")


def test_load_synthesizer_reports_missing_attribute() -> None:
    with pytest.raises(AttributeError):
        load_synthesizer("tests.eval.test_synth:no_such_factory")


def test_load_synthesizer_rejects_object_without_sample_rate() -> None:
    with pytest.raises(TypeError, match="sample_rate"):
        load_synthesizer("tests.eval.test_synth:make_broken")
