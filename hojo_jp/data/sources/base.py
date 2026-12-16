"""Common types shared by every dataset adapter (and by ``hojo_jp.data.pipeline``).

Every adapter yields :class:`RawUtterance` objects: decoded float32 mono audio at the
file's own sample rate (no resampling here) together with the original text and the
speaker key. Conversion (resampling, loudness, quality checks, latents) is the
pipeline's job.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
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


# --------------------------------------------------------------- declarative select

#: ``select`` as accepted by the adapters: a callable, or rules that YAML can express.
SelectSpec = Any

_OPS = ("min", "max", "eq", "ne", "in", "not_in", "lt", "gt")


def lookup(row: Mapping[str, Any], path: str) -> Any:
    """``"a.b.c"`` -> ``row["a"]["b"]["c"]`` (``None`` when a step is missing).

    A literal key containing dots wins over the nested path.
    """
    if path in row:
        return row[path]
    value: Any = row
    for part in path.split("."):
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        else:
            return None
    return value


def _number(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if out != out else out  # NaN -> None


def _rule_ok(row: Mapping[str, Any], rule: Mapping[str, Any]) -> bool:
    unknown = set(rule) - {"field", "missing", *_OPS}
    if unknown or "field" not in rule:
        raise ValueError(f"bad select rule {dict(rule)!r}; keys: field, missing, {_OPS}")
    value = lookup(row, str(rule["field"]))
    if value is None or (isinstance(value, str) and not value.strip()):
        return str(rule.get("missing", "keep")) == "keep"
    for op in ("min", "max", "lt", "gt"):
        if op not in rule:
            continue
        number = _number(value)
        if number is None:
            return str(rule.get("missing", "keep")) == "keep"
        limit = float(rule[op])
        if op == "min" and number < limit:
            return False
        if op == "max" and number > limit:
            return False
        if op == "lt" and not number < limit:
            return False
        if op == "gt" and not number > limit:
            return False
    if "eq" in rule and value != rule["eq"]:
        return False
    if "ne" in rule and value == rule["ne"]:
        return False
    if "in" in rule and value not in list(rule["in"]):
        return False
    return not ("not_in" in rule and value in list(rule["not_in"]))


def make_select(
    rules: Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> Callable[[Mapping[str, Any]], bool]:
    """Build ``select(row) -> bool`` from YAML-friendly rules (all must hold).

    Each rule is ``{field: "<dotted.path>", <op>: value, missing: keep|drop}`` with ops
    ``min``/``max`` (inclusive), ``lt``/``gt``, ``eq``/``ne``, ``in``/``not_in``.
    ``missing`` (default ``keep``) decides rows where the field is absent, empty or not
    a number for a numeric op. A mapping ``{"all": [...]}`` is the same as the list;
    ``{"any": [...]}`` keeps a row when one rule holds.
    """
    if isinstance(rules, Mapping):
        if set(rules) == {"all"}:
            return make_select(list(rules["all"]))
        if set(rules) == {"any"}:
            subs = [make_select([r]) for r in rules["any"]]
            return lambda row: any(s(row) for s in subs)
        rules = [rules]
    checked = [dict(r) for r in rules]
    for rule in checked:
        _rule_ok({}, rule)  # validate keys early (an empty row only exercises "missing")
    return lambda row: all(_rule_ok(row, rule) for rule in checked)


def as_select(select: SelectSpec) -> Callable[[Mapping[str, Any]], bool] | None:
    """``None`` | callable | rules (see :func:`make_select`) -> callable or ``None``."""
    if select is None or callable(select):
        return select
    if isinstance(select, (Mapping, list, tuple)):
        return make_select(select)
    raise TypeError(f"select must be a callable or rules, not {type(select).__name__}")
