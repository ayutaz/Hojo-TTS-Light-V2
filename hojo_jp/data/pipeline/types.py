"""Shared types of the preprocessing pipeline.

The pipeline receives :class:`RawUtteranceLike` objects (the ``RawUtterance`` dataclass of
``hojo_jp.data.sources.base``, written by another workstream) and wraps each one in an
:class:`Item`. Stages read and update items in batches. A stage never drops an item: it
calls :meth:`Item.reject` with a reason, so every input ends up in the per-shard record
file with the stage and reason that removed it (this is how acceptance rates are counted).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "Decision",
    "Item",
    "RawUtteranceLike",
    "Stage",
    "item_key",
]


@runtime_checkable
class RawUtteranceLike(Protocol):
    """Structural type of ``hojo_jp.data.sources.base.RawUtterance``.

    ``audio`` is float32 mono at ``sample_rate``. ``text_source`` tells where the text
    came from (for example ``"script"`` for the original game script or ``"asr"``).
    """

    source: str
    utt_id: str
    speaker_key: str
    audio: np.ndarray
    sample_rate: int
    text: str
    text_source: str
    meta: Mapping[str, Any]


def item_key(source: str, utt_id: str) -> str:
    """Globally unique key ``"<source>:<utt_id>"`` used as the record id in every store."""
    key = f"{source}:{utt_id}"
    if any(ch in key for ch in ("\t", "\n", "\r")):
        raise ValueError(f"utterance key must not contain tab/newline: {key!r}")
    return key


@dataclass(frozen=True)
class Decision:
    """Outcome of one stage for one item."""

    stage: str
    ok: bool
    reason: str = ""
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"stage": self.stage, "ok": self.ok}
        if self.reason:
            out["reason"] = self.reason
        if self.detail:
            out["detail"] = dict(self.detail)
        return out


@dataclass
class Item:
    """Mutable working record that flows through the stages.

    ``audio`` / ``sample_rate`` hold the *current* waveform (stages such as resampling and
    trimming replace it). ``metrics`` holds scalar measurements keyed ``"<stage>.<name>"``.
    """

    source: str
    utt_id: str
    speaker_key: str
    text: str
    text_source: str
    audio: np.ndarray
    sample_rate: int
    meta: dict[str, Any] = field(default_factory=dict)
    orig_sample_rate: int = 0
    orig_num_samples: int = 0
    decisions: list[Decision] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    # Filled by later stages.
    text_analysis: dict[str, Any] | None = None
    reading: str | None = None
    # Non-Japanese text (en / zh): the text as fed to the tokenizer and its frontend id
    # (``hojo_jp.data.pipeline.lang``). Japanese keeps these ``None`` (rendered from
    # ``text_analysis`` at training time).
    text_rendered: str | None = None
    frontend_id: str | None = None
    asr_text: str | None = None
    latent: np.ndarray | None = None  # [T, 64] float32 (VAE posterior mean, unscaled)
    speaker_embedding: np.ndarray | None = None  # [256] float32
    # Set by :meth:`release_audio` once the waveform is no longer needed.
    audio_sha256: str | None = None
    released_num_samples: int | None = None

    @classmethod
    def from_raw(cls, raw: RawUtteranceLike) -> Item:
        audio = np.asarray(raw.audio, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(
                f"{raw.source}:{raw.utt_id}: audio must be 1-D mono, got shape {audio.shape}"
            )
        return cls(
            source=str(raw.source),
            utt_id=str(raw.utt_id),
            speaker_key=str(raw.speaker_key),
            text=str(raw.text),
            text_source=str(raw.text_source),
            audio=audio,
            sample_rate=int(raw.sample_rate),
            meta={
                **dict(raw.meta or {}),
                **(
                    {"is_generic_speaker": True}
                    if getattr(raw, "is_generic_speaker", False)
                    else {}
                ),
            },
            orig_sample_rate=int(raw.sample_rate),
            orig_num_samples=int(audio.shape[0]),
        )

    @property
    def key(self) -> str:
        return item_key(self.source, self.utt_id)

    @property
    def num_samples(self) -> int:
        if self.released_num_samples is not None:
            return self.released_num_samples
        return int(self.audio.shape[0])

    @property
    def duration(self) -> float:
        """Current duration in seconds."""
        if self.sample_rate <= 0:
            return 0.0
        return float(self.num_samples) / float(self.sample_rate)

    def release_audio(self) -> None:
        """Hash the final waveform (16-bit PCM sha256) and drop it to free memory."""
        if self.released_num_samples is not None:
            return
        import hashlib

        pcm = np.clip(np.round(self.audio.astype(np.float64) * 32767.0), -32768, 32767)
        self.audio_sha256 = hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()
        self.released_num_samples = int(self.audio.shape[0])
        self.audio = np.zeros(0, dtype=np.float32)

    @property
    def orig_duration(self) -> float:
        if self.orig_sample_rate <= 0:
            return 0.0
        return float(self.orig_num_samples) / float(self.orig_sample_rate)

    @property
    def rejected(self) -> bool:
        return any(not d.ok for d in self.decisions)

    @property
    def rejection(self) -> Decision | None:
        """The first failing decision (the one that removed the item), if any."""
        for d in self.decisions:
            if not d.ok:
                return d
        return None

    def accept(self, stage: str, **detail: Any) -> None:
        self.decisions.append(Decision(stage=stage, ok=True, detail=detail))

    def reject(self, stage: str, reason: str, **detail: Any) -> None:
        self.decisions.append(Decision(stage=stage, ok=False, reason=reason, detail=detail))

    def set_metric(self, stage: str, name: str, value: Any) -> None:
        if isinstance(value, np.generic):
            value = value.item()
        self.metrics[f"{stage}.{name}"] = value


class Stage(Protocol):
    """A pipeline stage.

    ``process`` receives only the items that are still alive (not rejected) and must,
    for each of them, either call ``item.accept(self.name, ...)`` or
    ``item.reject(self.name, reason, ...)`` (or leave decisions untouched when the stage
    only annotates). Stages are constructed from a plain mapping (the YAML section).
    """

    name: str

    def process(self, items: Sequence[Item]) -> None: ...
