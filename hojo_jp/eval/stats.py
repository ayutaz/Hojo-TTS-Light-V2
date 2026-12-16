"""Aggregation and uncertainty for per-row metrics.

* Headline value = **macro mean over sentences** (CuteTTS-jp ``cer_mean`` / ``cer_reading_mean``),
  over rows with ``status == "ok"`` and a non-``None`` value. ``micro`` (total edits /
  total reference chars) is reported next to it.
* Every mean comes with a percentile-bootstrap 95% CI. CuteTTS-jp misread run rankings
  with a 30-sentence set (MDE ~6.9pt); a mean without its interval is not reported.
* Rows flagged ``hit_max_length`` are counted separately and a mean excluding them is
  given (stop failures are not reading errors; CuteTTS-jp ``evalstats.summarize``).
* :func:`paired_compare` ports CuteTTS-jp ``evalstats.paired_compare`` (paired bootstrap,
  MDE at 80% power) -- runs must be aligned **by text / id, never by index**.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

Z80 = 2.802  # 1.96 + 0.84: two-sided 5%, power 80%

#: metric -> row key holding its reference length (for micro averages)
REF_LEN_KEYS: dict[str, str] = {
    "cer": "ref_len",
    "cer_numeric": "ref_len",
    "cer_std": "ref_len",
}


def bootstrap_mean_ci(
    values: Sequence[float], *, seed: int = 42, resamples: int = 10_000, level: float = 0.95
) -> tuple[float, float]:
    if not values:
        return (math.nan, math.nan)
    if len(values) == 1:
        return (float(values[0]), float(values[0]))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(resamples))
    alpha = (1.0 - level) / 2.0
    return (means[int(resamples * alpha)], means[min(resamples - 1, int(resamples * (1 - alpha)))])


def percentile_cutetts(values: Sequence[float], q: float) -> float | None:
    """CuteTTS-jp's p90: ``sorted(v)[int(n*q)-1]``, only when n >= 10."""
    if len(values) < 10:
        return None
    ordered = sorted(values)
    return ordered[int(len(ordered) * q) - 1]


@dataclass(frozen=True)
class PairedComparison:
    n: int
    difference: float  # mean(b - a); negative = b is better for error rates
    sd: float
    low: float
    high: float
    worse: int
    better: int
    unchanged: int
    mde: float

    @property
    def significant(self) -> bool:
        return not (self.low <= 0.0 <= self.high)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["significant"] = self.significant
        return d


def paired_compare(
    a: Sequence[float], b: Sequence[float], *, seed: int = 42, resamples: int = 10_000
) -> PairedComparison:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    if len(a) < 2:
        raise ValueError("need at least 2 paired values")
    diff = [float(y) - float(x) for x, y in zip(a, b, strict=True)]
    lo, hi = bootstrap_mean_ci(diff, seed=seed, resamples=resamples)
    sd = statistics.stdev(diff)
    return PairedComparison(
        n=len(diff),
        difference=statistics.fmean(diff),
        sd=sd,
        low=lo,
        high=hi,
        worse=sum(d > 0 for d in diff),
        better=sum(d < 0 for d in diff),
        unchanged=sum(d == 0 for d in diff),
        mde=Z80 * sd / math.sqrt(len(diff)),
    )


def required_n(sd: float, difference: float) -> int:
    if difference <= 0:
        raise ValueError("difference must be positive")
    return int(math.ceil((Z80 * sd / difference) ** 2))


def _metric_summary(rows: Sequence[Mapping[str, Any]], key: str, *, seed: int) -> dict[str, Any]:
    picked = [r for r in rows if r.get(key) is not None]
    values = [float(r[key]) for r in picked]
    if not values:
        return {"n": 0}
    kept = [float(r[key]) for r in picked if "hit_max_length" not in (r.get("flags") or ())]
    lo, hi = bootstrap_mean_ci(values, seed=seed)
    out: dict[str, Any] = {
        "n": len(values),
        "mean": statistics.fmean(values),
        "ci95": [lo, hi],
        "median": statistics.median(values),
        "p90": percentile_cutetts(values, 0.9),
        "min": min(values),
        "max": max(values),
        "n_over_one": sum(v > 1.0 for v in values),
        "mean_excl_truncated": statistics.fmean(kept) if kept else None,
        "micro": None,
    }
    len_key = REF_LEN_KEYS.get(key)
    if len_key:
        total = sum(int(r.get(len_key) or 0) for r in picked)
        if total:
            out["micro"] = sum(float(r[key]) * int(r.get(len_key) or 0) for r in picked) / total
    return out


def summarize_rows(
    rows: Iterable[Mapping[str, Any]], *, metrics: Sequence[str], seed: int = 42
) -> dict[str, Any]:
    rows = list(rows)
    ok = [r for r in rows if r.get("status") == "ok"]
    flags: Counter[str] = Counter()
    for r in rows:
        flags.update(r.get("flags") or ())
    summary: dict[str, Any] = {
        "n_rows": len(rows),
        "n_ok": len(ok),
        "n_failed": len(rows) - len(ok),
        "n_truncated": flags.get("hit_max_length", 0),
        "n_any_flag": sum(bool(r.get("flags")) for r in rows),
        "flags": dict(sorted(flags.items())),
    }
    for key in metrics:
        summary[key] = _metric_summary(ok, key, seed=seed)
    return summary


def group_summaries(
    rows: Iterable[Mapping[str, Any]], *, by: str, metrics: Sequence[str], seed: int = 42
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r.get(by)), []).append(r)
    return {g: summarize_rows(rs, metrics=metrics, seed=seed) for g, rs in sorted(groups.items())}
