"""ASR backend protocol and the mock used in CI."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

import numpy as np

ASR_SAMPLE_RATE = 16_000


@runtime_checkable
class ASRBackend(Protocol):
    name: str

    def transcribe(self, wav: np.ndarray, sample_rate: int, *, key: str | None = None) -> str:
        """Transcribe mono float32 audio. ``key`` (row id) is only used by mocks/caches."""
        ...

    def describe(self) -> dict[str, Any]: ...


class MockASR:
    """Deterministic fake: transcript by row key, or by a function of the audio."""

    name = "mock"

    def __init__(
        self,
        mapping: Mapping[str, str] | None = None,
        fn: Callable[[np.ndarray, int, str | None], str] | None = None,
        **_: Any,
    ) -> None:
        self.mapping = dict(mapping or {})
        self.fn = fn

    def transcribe(self, wav: np.ndarray, sample_rate: int, *, key: str | None = None) -> str:
        if self.fn is not None:
            return self.fn(wav, sample_rate, key)
        return self.mapping.get(key or "", "")

    def describe(self) -> dict[str, Any]:
        return {"backend": "mock", "model": "mock", "language": "ja"}
