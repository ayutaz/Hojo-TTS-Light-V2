"""Synthesizer protocol shared by the evaluation runner and the performance harness.

A *synthesizer* is any object with an integer ``sample_rate`` attribute that can be called
as ``synth(text, *, reference_audio=None, reference_text=None, seed=None)`` and returns
either one mono float32 waveform (``np.ndarray``) or an iterable of waveform chunks
(streaming). :func:`collect_audio` turns either form into one array.

Synthesizers are built from a spec string ``"package.module:factory"``; ``factory(**options)``
must return the synthesizer. Short names for the built-in adapters are listed in
:data:`SHORTCUTS` (``"dummy"``, ``"hojo_torch"``, ``"hojo_onnx"``).
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np

from .audio import to_mono

SHORTCUTS: dict[str, str] = {
    "dummy": "hojo_jp.eval.adapters.dummy:create",
    "hojo_torch": "hojo_jp.eval.adapters.hojo_torch:create",
    "hojo_onnx": "hojo_jp.eval.adapters.hojo_onnx:create",
}


@runtime_checkable
class Synthesizer(Protocol):
    """Callable text-to-speech front end used by the evaluation code."""

    sample_rate: int

    def __call__(
        self,
        text: str,
        *,
        reference_audio: str | None = None,
        reference_text: str | None = None,
        seed: int | None = None,
    ) -> np.ndarray | Iterable[np.ndarray]: ...


def load_synthesizer(spec: str, options: Mapping[str, Any] | None = None) -> Synthesizer:
    """Build a synthesizer from ``"package.module:factory"`` (or a short name)."""
    target = SHORTCUTS.get(spec, spec)
    module_name, sep, attr_path = target.partition(":")
    if not sep or not module_name or not attr_path:
        raise ValueError(
            f"synthesizer spec must look like 'package.module:factory' "
            f"(or one of {sorted(SHORTCUTS)}), got {spec!r}"
        )
    module = importlib.import_module(module_name)
    factory: Any = module
    for name in attr_path.split("."):
        factory = getattr(factory, name)
    if not callable(factory):
        raise TypeError(f"{target} is not callable")
    synth = factory(**dict(options or {}))
    rate = getattr(synth, "sample_rate", None)
    if not isinstance(rate, int) or isinstance(rate, bool) or rate <= 0:
        raise TypeError(
            f"{target} returned {type(synth).__name__} without a positive int sample_rate"
        )
    if not callable(synth):
        raise TypeError(f"{target} returned a non-callable {type(synth).__name__}")
    return cast(Synthesizer, synth)


def _as_mono(chunk: Any) -> np.ndarray:
    arr = np.asarray(chunk, dtype=np.float32)
    if arr.ndim == 2 and 1 in arr.shape:
        return arr.reshape(-1)
    if arr.ndim == 0:
        return arr.reshape(1)
    return to_mono(arr)


def collect_audio(output: np.ndarray | Iterable[np.ndarray]) -> np.ndarray:
    """Return one mono float32 waveform from a full array or an iterable of chunks."""
    if isinstance(output, np.ndarray) or hasattr(output, "__array__"):  # e.g. a CPU tensor
        return _as_mono(output)
    parts = [part for part in (_as_mono(chunk) for chunk in output) if part.size]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32, copy=False)
