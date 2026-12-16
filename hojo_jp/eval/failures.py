"""Generation-failure detectors (per row).

Failures are reported as flags *next to* CER instead of being folded into it, because
CER mixes "mispronounced" with "did not stop" / "stopped early" (CuteTTS-jp evalstats:
rows stuck at ``max_decode_length`` are a stop failure, not a reading error).

Text side (on :func:`normalize_standard` strings, alignment from :mod:`.cer`):

* ``truncated_end``  -- trailing reference chars deleted (文末欠落)
* ``truncated_start``-- leading reference chars deleted
* ``extra_tail``     -- trailing inserted chars after the last reference char (末尾の余計な発話)
* ``repetition``     -- a unit repeated more often than in the reference (繰り返し).
  Single chars need ``repeat_min_count_char`` (5, as in the Kana-RL paper), longer units
  ``repeat_min_count_unit``.
* ``runaway``        -- hypothesis much longer than the reference
* ``empty_transcript``
* ``asr_disagreement`` -- primary vs secondary ASR differ a lot (Sarashina2.2-TTS uses
  this to catch Whisper hallucinations; the secondary should be non-autoregressive,
  e.g. parakeet-tdt_ctc-0.6b-ja / ReazonSpeech NeMo)

Signal side (a ``SignalStats.to_dict()`` mapping from :mod:`.acoustic`):

* ``silent``, ``nonfinite_audio``, ``hit_max_length``, ``long_leading_silence``,
  ``long_trailing_silence``, ``long_pause``

``generation_failed`` (synthesis raised / file missing) suppresses everything else.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .cer import align, char_error, prefix_distances
from .textnorm import normalize_standard


@dataclass(frozen=True)
class FailureThresholds:
    tail_min_chars: int = 2
    tail_min_frac: float = 0.1
    repeat_min_count_char: int = 5
    repeat_min_count_unit: int = 3
    repeat_max_unit: int = 12
    runaway_ratio: float = 2.0
    runaway_min_extra: int = 5
    disagreement_cer: float = 0.3
    max_length_tolerance_s: float = 0.5
    edge_silence_s: float = 1.0
    long_pause_s: float = 1.5


@dataclass(frozen=True)
class FailureReport:
    flags: tuple[str, ...]
    tail_deleted: int = 0
    head_deleted: int = 0
    tail_inserted: int = 0
    repeat_unit: str = ""
    repeat_count: int = 0
    insertion_ratio: float | None = None
    asr_disagreement_cer: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["flags"] = list(self.flags)
        return d


def longest_repeat(text: str, max_unit: int = 12) -> tuple[str, int]:
    """Most-repeated consecutive unit: ``(unit, count)``; ties -> shorter unit."""
    best_unit, best_count = "", 0
    n = len(text)
    for size in range(1, min(max_unit, n) + 1):
        for start in range(n - size + 1):
            unit = text[start : start + size]
            count, pos = 1, start + size
            while text[pos : pos + size] == unit:
                count += 1
                pos += size
            if count > best_count:
                best_unit, best_count = unit, count
    return best_unit, best_count


def _count_run(text: str, unit: str) -> int:
    """Longest consecutive run of ``unit`` in ``text``."""
    best = 0
    size = len(unit)
    if not size:
        return 0
    for start in range(len(text)):
        count, pos = 0, start
        while text[pos : pos + size] == unit:
            count += 1
            pos += size
        best = max(best, count)
    return best


def detect_failures(
    reference: str,
    hypothesis: str | None,
    *,
    secondary: str | None = None,
    signal: Mapping[str, Any] | None = None,
    max_duration_s: float | None = None,
    error: str | None = None,
    thresholds: FailureThresholds | None = None,
) -> FailureReport:
    th = thresholds or FailureThresholds()
    if error is not None or hypothesis is None:
        return FailureReport(flags=("generation_failed",))

    flags: list[str] = []
    ref = normalize_standard(reference)
    hyp = normalize_standard(hypothesis)

    tail_deleted = head_deleted = tail_inserted = 0
    repeat_unit, repeat_count = "", 0
    insertion_ratio: float | None = None
    if ref:
        ops = align(ref, hyp)
        hyp_prefix, ref_prefix = prefix_distances(ref, hyp)
        # smallest hyp prefix that matches the whole reference best -> rest is extra speech
        best = min(hyp_prefix)
        tail_inserted = len(hyp) - hyp_prefix.index(best)
        # longest ref prefix that the whole hypothesis matches best -> rest is missing
        best_r = min(ref_prefix)
        tail_deleted = len(ref) - (len(ref_prefix) - 1 - ref_prefix[::-1].index(best_r))
        for op in ops:
            if op.kind != "D":
                break
            head_deleted += 1
        edge_min = max(th.tail_min_chars, th.tail_min_frac * len(ref))
        if not hyp:
            flags.append("empty_transcript")
        else:
            if tail_deleted >= edge_min:
                flags.append("truncated_end")
            if head_deleted >= edge_min:
                flags.append("truncated_start")
            if tail_inserted >= edge_min:
                flags.append("extra_tail")
        insertion_ratio = len(hyp) / len(ref)
        if insertion_ratio > th.runaway_ratio and len(hyp) - len(ref) >= th.runaway_min_extra:
            flags.append("runaway")

    if hyp:
        repeat_unit, repeat_count = longest_repeat(hyp, th.repeat_max_unit)
        need = th.repeat_min_count_char if len(repeat_unit) == 1 else th.repeat_min_count_unit
        if repeat_count >= need and repeat_count > _count_run(ref, repeat_unit):
            flags.append("repetition")

    disagreement: float | None = None
    if secondary is not None:
        sec = normalize_standard(secondary)
        base = hyp if hyp else sec
        if base:
            disagreement = char_error(base, sec).value
            if disagreement is not None and disagreement > th.disagreement_cer:
                flags.append("asr_disagreement")

    if signal is not None:
        if signal.get("is_silent"):
            flags.append("silent")
        if signal.get("has_nonfinite"):
            flags.append("nonfinite_audio")
        dur = float(signal.get("duration_s") or 0.0)
        if max_duration_s is not None and dur >= max_duration_s - th.max_length_tolerance_s:
            flags.append("hit_max_length")
        if float(signal.get("leading_silence_s") or 0.0) > th.edge_silence_s:
            flags.append("long_leading_silence")
        if float(signal.get("trailing_silence_s") or 0.0) > th.edge_silence_s:
            flags.append("long_trailing_silence")
        if float(signal.get("longest_pause_s") or 0.0) > th.long_pause_s:
            flags.append("long_pause")

    return FailureReport(
        flags=tuple(flags),
        tail_deleted=tail_deleted,
        head_deleted=head_deleted,
        tail_inserted=tail_inserted,
        repeat_unit=repeat_unit,
        repeat_count=repeat_count,
        insertion_ratio=insertion_ratio,
        asr_disagreement_cer=disagreement,
    )
