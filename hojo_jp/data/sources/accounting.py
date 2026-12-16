"""Reconcile "what the index says" with "what was actually extracted", per shard.

Background: in CuteTTS-jp a split gol game (``<game>_part1.tar`` / ``_part2.tar``) was
silently dropped - 170 h (52 %) vanished without any error. Every adapter therefore
counts, per shard:

* ``expected``: entries selected from the shard's index / central directory / metadata
  (after the caller's intentional filters such as speaker selection),
* ``extracted``: utterances actually yielded, with their decoded durations,
* ``missing[reason]``: selected entries that could not be produced, with a reason.

:meth:`ShardAccounting.finalize` warns on any gap, raises
:class:`IncompleteShardError` when the missing (or unaccounted) share exceeds the
threshold, and appends one JSON line per shard to a report file.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from hojo_jp.data.sources.base import SourceError

DEFAULT_MAX_MISSING_RATIO = 0.01
DEFAULT_DURATION_TOLERANCE = 0.02
_MAX_EXAMPLES = 5


class IncompleteShardError(SourceError):
    """Too many selected entries of a shard could not be extracted."""


@dataclass
class ShardReport:
    source: str
    shard: str
    expected_count: int
    expected_seconds: float
    extracted_count: int
    extracted_seconds: float
    missing: dict[str, int]
    missing_seconds: float
    unaccounted_count: int
    examples: dict[str, list[str]]
    partial: bool
    ok: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ShardAccounting:
    """Counters for one shard. Call ``expect`` for each selected index entry, then
    exactly one of ``extracted`` / ``miss`` for it."""

    def __init__(self, source: str, shard: str) -> None:
        self.source = source
        self.shard = shard
        self.expected_count = 0
        self.expected_seconds = 0.0
        self.extracted_count = 0
        self.extracted_seconds = 0.0
        self.missing: Counter[str] = Counter()
        self.missing_seconds = 0.0
        self.examples: dict[str, list[str]] = {}
        self.notes: list[str] = []

    def note(self, message: str) -> None:
        """Extra warning to include in the report (e.g. members not in the index)."""
        self.notes.append(f"{self.source}/{self.shard}: {message}")

    def expect(self, seconds: float = 0.0, n: int = 1) -> None:
        self.expected_count += n
        self.expected_seconds += float(seconds)

    def extracted(self, seconds: float) -> None:
        self.extracted_count += 1
        self.extracted_seconds += float(seconds)

    def miss(self, reason: str, seconds: float = 0.0, detail: str | None = None) -> None:
        self.missing[reason] += 1
        self.missing_seconds += float(seconds)
        if detail is not None:
            bucket = self.examples.setdefault(reason, [])
            if len(bucket) < _MAX_EXAMPLES:
                bucket.append(detail)

    def finalize(
        self,
        *,
        report_path: Path | None = None,
        max_missing_ratio: float = DEFAULT_MAX_MISSING_RATIO,
        duration_tolerance: float = DEFAULT_DURATION_TOLERANCE,
        partial: bool = False,
    ) -> ShardReport:
        """Check the counters, log warnings, write the report, raise on failure.

        ``partial=True`` (iteration stopped by ``limit`` or resumed with ``start``)
        only checks the missing ratio among processed entries; the expected-vs-
        extracted totals are not comparable then.
        """
        missing_total = sum(self.missing.values())
        processed = self.extracted_count + missing_total
        unaccounted = 0 if partial else max(0, self.expected_count - processed)
        warnings: list[str] = list(self.notes)
        failures: list[str] = []
        label = f"{self.source}/{self.shard}"

        if missing_total:
            ratio = missing_total / max(1, processed)
            msg = (
                f"{label}: {missing_total}/{processed} entries missing ({ratio:.1%}): "
                f"{dict(self.missing)}"
            )
            (failures if ratio > max_missing_ratio else warnings).append(msg)
        if not partial:
            if unaccounted:
                ratio = unaccounted / max(1, self.expected_count)
                msg = (
                    f"{label}: {unaccounted}/{self.expected_count} expected entries "
                    f"unaccounted (neither extracted nor reported missing)"
                )
                (failures if ratio > max_missing_ratio else warnings).append(msg)
            if processed > self.expected_count:
                warnings.append(f"{label}: processed {processed} > expected {self.expected_count}")
            if self.expected_seconds > 0:
                accounted = self.extracted_seconds + self.missing_seconds
                gap = abs(self.expected_seconds - accounted) / self.expected_seconds
                if gap > duration_tolerance:
                    warnings.append(
                        f"{label}: expected {self.expected_seconds:.1f} seconds but "
                        f"extracted {self.extracted_seconds:.1f} + missing "
                        f"{self.missing_seconds:.1f} seconds ({gap:.1%} gap)"
                    )

        report = ShardReport(
            source=self.source,
            shard=self.shard,
            expected_count=self.expected_count,
            expected_seconds=round(self.expected_seconds, 3),
            extracted_count=self.extracted_count,
            extracted_seconds=round(self.extracted_seconds, 3),
            missing=dict(self.missing),
            missing_seconds=round(self.missing_seconds, 3),
            unaccounted_count=unaccounted,
            examples=self.examples,
            partial=partial,
            ok=not failures,
            warnings=warnings + failures,
        )
        for message in warnings:
            logger.warning(message)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with report_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(report.to_dict(), ensure_ascii=False) + "\n")
        if failures:
            for message in failures:
                logger.error(message)
            raise IncompleteShardError("; ".join(failures))
        return report


@dataclass
class AccountingOptions:
    """Per-adapter settings for :meth:`ShardAccounting.finalize`."""

    report_path: Path | None = None
    max_missing_ratio: float = DEFAULT_MAX_MISSING_RATIO
    duration_tolerance: float = DEFAULT_DURATION_TOLERANCE

    def __post_init__(self) -> None:
        if self.report_path is not None and not isinstance(self.report_path, Path):
            self.report_path = Path(self.report_path)

    @classmethod
    def of(
        cls, value: AccountingOptions | Mapping[str, Any] | None, **defaults: Any
    ) -> AccountingOptions:
        """``None`` -> defaults, a mapping (YAML ``kwargs.accounting``) -> options.

        ``defaults`` are the adapter's own defaults (e.g. JVS allows 5 % missing); keys of
        the mapping override them.
        """
        if isinstance(value, cls):
            return value
        if value is None:
            return cls(**defaults)
        if isinstance(value, Mapping):
            unknown = set(value) - {"report_path", "max_missing_ratio", "duration_tolerance"}
            if unknown:
                raise ValueError(f"unknown accounting keys {sorted(unknown)}")
            return cls(**{**defaults, **dict(value)})
        raise TypeError(
            f"accounting must be AccountingOptions or a mapping, not {type(value).__name__}"
        )

    def finalize(self, acc: ShardAccounting, *, partial: bool) -> ShardReport:
        return acc.finalize(
            report_path=self.report_path,
            max_missing_ratio=self.max_missing_ratio,
            duration_tolerance=self.duration_tolerance,
            partial=partial,
        )
