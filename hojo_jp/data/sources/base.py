"""Common types shared by every dataset adapter (and by ``hojo_jp.data.pipeline``).

Every adapter yields :class:`RawUtterance` objects: decoded float32 mono audio at the
file's own sample rate (no resampling here) together with the original text and the
speaker key. Conversion (resampling, loudness, quality checks, latents) is the
pipeline's job.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

TextSource = Literal["script", "asr", "manual"]
TEXT_SOURCES: frozenset[str] = frozenset({"script", "asr", "manual"})
#: ``meta`` key holding the utterance's index in its shard's selection order (the unit
#: of ``start=`` and of resume cursors). Optional; see ``cursor.iter_resumable``.
SHARD_POSITION_KEY = "shard_position"


@dataclass
class RawUtterance:
    """One utterance as read from a source dataset.

    Attributes:
        source: Short dataset name (``"gol"``, ``"moe"``, ``"emilia_ja"`` ...).
        utt_id: ID that is unique inside ``source`` and stable across runs.
        speaker_key: ``"<source>/<...>"``. For gol it is ``"gol/<game_id>/<speaker>"``.
        audio: float32 mono waveform in [-1, 1].
        sample_rate: Sample rate of ``audio`` (the file's native rate).
        text: Original text (game script, ASR output or manual transcript).
        text_source: ``"script"`` | ``"asr"`` | ``"manual"``.
        meta: Extra fields of the original row (gender, DNSMOS, duration ...).
        is_generic_speaker: True when the speaker label is a generic name
            (``"？？？"``, ``"男子生徒"`` ...) that mixes several voices.
    """

    source: str
    utt_id: str
    speaker_key: str
    audio: np.ndarray
    sample_rate: int
    text: str
    text_source: str
    meta: dict[str, Any] = field(default_factory=dict)
    is_generic_speaker: bool = False

    def __post_init__(self) -> None:
        if self.text_source not in TEXT_SOURCES:
            raise ValueError(f"text_source must be one of {sorted(TEXT_SOURCES)}")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return float(len(self.audio)) / float(self.sample_rate)


@runtime_checkable
class Source(Protocol):
    """Shared adapter interface.

    ``iter_utterances`` yields utterances in a deterministic order inside each shard,
    so a position (number of utterances already yielded) is a valid resume cursor.
    Adapters in this package also accept ``start: int = 0`` (skip that many
    utterances of the shard without fetching them when possible); see
    :func:`hojo_jp.data.sources.cursor.iter_resumable`.
    """

    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None
    ) -> Iterator[RawUtterance]: ...

    def list_shards(self) -> list[str]: ...


class SourceError(RuntimeError):
    """Raised for unrecoverable adapter errors (bad archive, HTTP failure ...)."""
