"""Text analysis stage: Japanese frontend analysis, reading, and a text/audio length check.

For every live item the stage

1. rejects empty text (``empty_text``) and text without any letter or digit
   (``no_lexical_content``: only punctuation / symbols / spaces),
2. analyzes the text with an :class:`Analyzer` and stores the JSON form in
   ``item.text_analysis`` and the reading (hiragana) in ``item.reading``
   (``analysis_failed`` when the analyzer raises),
3. optionally rejects items whose duration does not fit the text length
   (``text_audio_length_mismatch``).

Language
--------
The language of an item is ``config.language`` when set, else ``meta["language"]`` of the
source, else ``ja`` (:func:`hojo_jp.data.pipeline.lang.item_language`); it is written back
to ``meta["language"]`` so the manifest row carries it. Only Japanese is analyzed. English
and Chinese never reach the analyzer (no Mecari, no reading): the stage stores
``item.text_rendered`` (the raw text as the upstream inference tokenizes it,
:func:`~hojo_jp.data.pipeline.lang.upstream_raw_text`) and ``item.frontend_id``
(``upstream-raw-<lang>-r1``); the length check still runs, with the thresholds of the
config (set them per language: the defaults are for Japanese characters).

Analyzers
---------
``auto`` (default) uses :mod:`hojo_jp.text` (Mecari) when it can be imported *and* one
probe analysis succeeds (the Mecari model must be cached); otherwise it falls back to
``simple``. Which one ran is stored per item in ``metrics["text.analyzer"]`` and in the
accept decision (``detail["analyzer"]``).

* ``hojo_text``: :func:`hojo_jp.text.analyze`. ``text_analysis`` = ``Analysis.to_dict()``.
  Reading = the tokens' ``reading`` (``readings`` model) when every spoken token has
  one, else the pronunciation parts (``pron``; long vowels as ``ー``: ``きょー``).
* ``pyopenjtalk``: reading only (``text_analysis`` stays ``None`` so nothing downstream
  mistakes it for an ``Analysis``). Same rule as CuteTTS-jp ``yomi.reading_form``
  (the ``read`` field, symbol / filler words skipped). Needs ``pyopenjtalk`` installed.
* ``simple``: no analysis (``text_analysis=None``). Reading = NFKC, symbols removed,
  katakana -> hiragana; ``None`` when anything other than kana is left (kanji, Latin,
  digits). Good enough for kana-only text and as a fallback; it never fails.

Character count (for the seconds-per-character check)
-----------------------------------------------------
``length_unit="chars"`` (default): characters of the NFKC text after removing every
Unicode punctuation / symbol / separator / control character (:func:`strip_symbols`).
Kanji, kana, ``ー``, Latin letters and digits count 1 each. This is the unit of
CuteTTS-jp's ``DEFAULT_MAX_SECONDS_PER_CHAR`` (0.40), except that CuteTTS-jp counts
``len(text.strip())`` *including* punctuation; ``……`` heavy game lines therefore get a
slightly higher ratio here (stricter), which is the intent (dots are not spoken).
``length_unit="reading"``: kana of ``item.reading`` (about one mora per kana); falls
back to ``chars`` when there is no reading. The default thresholds are for ``chars``.

The check is skipped below ``min_chars_for_ratio`` characters (the ratio of a 1-2
character text is dominated by silence), and each bound can be disabled with ``None``.
"""

from __future__ import annotations

import importlib
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Protocol, runtime_checkable

from loguru import logger

from .lang import (
    DEFAULT_LANGUAGE,
    item_language,
    normalize_language,
    raw_frontend_id,
    upstream_raw_text,
)
from .types import Item

__all__ = [
    "ANALYZER_KINDS",
    "DEFAULT_MAX_SECONDS_PER_CHAR",
    "DEFAULT_MIN_SECONDS_PER_CHAR",
    "Analyzer",
    "HojoTextAnalyzer",
    "OpenJTalkAnalyzer",
    "SimpleAnalyzer",
    "TextConfig",
    "TextStage",
    "analyzer_reading_fn",
    "build_analyzer",
    "count_chars",
    "is_kana_reading",
    "reading_from_analysis_dict",
    "simple_reading",
    "strip_symbols",
    "to_hiragana",
]

DEFAULT_MAX_SECONDS_PER_CHAR = 0.40
"""Upper bound of ``duration / characters``. Taken from CuteTTS-jp
(``cutetts.training.manifest.DEFAULT_MAX_SECONDS_PER_CHAR``): natural Japanese speech is
0.10-0.20 s/char; one game corpus had 41.6% of its lines above 0.40 because the text was
cut (19.4 s of audio for 5 characters). Training on such pairs taught the model to keep
talking after the text ended (15% of generations hit the 64 s limit, CER 35.8% -> 51.6%).
At 0.40 the clean corpus loses 1.4% and the contaminated one is brought to the same level.
"""

DEFAULT_MIN_SECONDS_PER_CHAR = 0.04
"""Lower bound of ``duration / characters`` (audio too short for the text, e.g. a clip
cut in the middle of the line). Very fast speech is about 10 morae/s and a kanji is about
2 morae, so even kanji-heavy fast lines stay above ~0.05 s/char; 0.04 only catches pairs
whose audio clearly cannot contain the whole text. Not from a measurement: tune it on the
``text.seconds_per_char`` distribution of real shards.
"""

ANALYZER_KINDS = ("auto", "hojo_text", "pyopenjtalk", "simple")
LENGTH_UNITS = ("chars", "reading")

_KATA_FIRST, _KATA_LAST = 0x30A1, 0x30F6  # ァ .. ヶ (same range as CuteTTS-jp to_hiragana)
_HIRA_FIRST, _HIRA_LAST = 0x3041, 0x3096  # ぁ .. ゖ
LONG_VOWEL = "ー"

# pyopenjtalk parts of speech skipped by CuteTTS-jp ``yomi.reading_form``.
_OJT_SKIP_POS = frozenset({"記号", "フィラー", "その他"})


# -- character helpers ---------------------------------------------------------------


def to_hiragana(text: str) -> str:
    """Katakana -> hiragana (``ー`` and everything else unchanged)."""
    return "".join(chr(ord(c) - 0x60) if _KATA_FIRST <= ord(c) <= _KATA_LAST else c for c in text)


def _is_symbol(ch: str) -> bool:
    # P* punctuation, S* symbols, Z* separators (spaces), C* control / format.
    # This is a superset of CuteTTS-jp's _PUNCT (evaluate_japanese_cer.py) minus "ー":
    # ``ー`` is a letter (Lm) and is kept here; CER normalization removes it separately.
    return unicodedata.category(ch)[0] in "PSZC"


def strip_symbols(text: str) -> str:
    """NFKC, then remove every punctuation / symbol / space / control character."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if not _is_symbol(c))


def count_chars(text: str) -> int:
    """Number of characters used for the seconds-per-character check (see module doc)."""
    return len(strip_symbols(text))


def is_kana_reading(text: str) -> bool:
    """True if ``text`` is only hiragana and ``ー`` (the form of ``item.reading``)."""
    return all(_HIRA_FIRST <= ord(c) <= _HIRA_LAST or c == LONG_VOWEL for c in text)


def _kana_or_none(text: str) -> str | None:
    s = to_hiragana(strip_symbols(text))
    return s if is_kana_reading(s) else None


def simple_reading(text: str) -> str | None:
    """Reading without a frontend: NFKC, symbols removed, katakana -> hiragana.

    ``None`` when anything but kana remains (kanji, Latin, digits): the reading of those
    is unknown without a dictionary.
    """
    return _kana_or_none(text)


def _speech_parts(token: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [p for p in token.get("parts", ()) if not p.get("special", False) and p.get("pron")]


def reading_from_analysis_dict(d: Mapping[str, Any]) -> str | None:
    """Reading (hiragana) of an ``Analysis.to_dict()`` record.

    Uses the tokens' ``reading`` (``readings`` model) when every spoken token has one,
    otherwise the non-special pronunciation parts. Symbols are removed; ``ー`` kept.
    """
    tokens = list(d.get("tokens", ()))
    spoken = [t for t in tokens if _speech_parts(t)]
    if spoken and all(t.get("reading") is not None for t in spoken):
        pieces = [str(t.get("reading") or "") for t in tokens]
    else:
        pieces = ["".join(str(p["pron"]) for p in _speech_parts(t)) for t in tokens]
    return _kana_or_none("".join(pieces))


# -- analyzers -----------------------------------------------------------------------


@runtime_checkable
class Analyzer(Protocol):
    """Pluggable text analyzer.

    ``analyze`` may raise (the stage rejects the item with ``analysis_failed``).
    ``to_json`` returns a JSON-serializable dict, or ``None`` for "no analysis".
    ``reading`` returns the hiragana reading (``ー`` allowed, no symbols) or ``None``.
    """

    name: str

    def analyze(self, text: str) -> Any: ...

    def to_json(self, analysis: Any) -> dict[str, Any] | None: ...

    def reading(self, analysis: Any) -> str | None: ...


class SimpleAnalyzer:
    """No frontend: ``text_analysis=None`` and :func:`simple_reading`."""

    name = "simple"

    def __init__(self, note: str | None = None) -> None:
        #: Why ``auto`` fell back to this analyzer (``None`` when chosen explicitly).
        self.note = note

    def analyze(self, text: str) -> str:
        return text

    def to_json(self, analysis: Any) -> dict[str, Any] | None:
        return None

    def reading(self, analysis: Any) -> str | None:
        return simple_reading(str(analysis))


class HojoTextAnalyzer:
    """:func:`hojo_jp.text.analyze` (Mecari). ``analyze_fn`` replaces it (tests, options).

    To use the ``readings`` model (``reading`` per token, closer to CuteTTS-jp's
    ``read``), pass ``analyze_fn=functools.partial(analyze,
    frontend=MecariFrontend(readings=True))``.
    """

    name = "hojo_text"
    note: str | None = None

    def __init__(self, analyze_fn: Callable[[str], Any] | None = None) -> None:
        if analyze_fn is None:
            mod = importlib.import_module("hojo_jp.text")
            analyze_fn = getattr(mod, "analyze", None)
            if analyze_fn is None:
                raise ImportError("hojo_jp.text has no analyze()")
        self._analyze = analyze_fn

    def analyze(self, text: str) -> Any:
        return self._analyze(text)

    def to_json(self, analysis: Any) -> dict[str, Any] | None:
        if hasattr(analysis, "to_dict"):
            out = analysis.to_dict()
        else:
            out = dict(analysis)
        if not isinstance(out, dict):
            raise TypeError(f"analysis.to_dict() returned {type(out).__name__}")
        return out

    def reading(self, analysis: Any) -> str | None:
        d = self.to_json(analysis)
        return None if d is None else reading_from_analysis_dict(d)


class OpenJTalkAnalyzer:
    """Reading by pyopenjtalk, identical in rule to CuteTTS-jp ``yomi.reading_form``.

    Reading only: ``to_json`` returns ``None``. Needs ``pyopenjtalk`` (not a project
    dependency; import fails with ImportError when it is missing).
    """

    name = "pyopenjtalk"
    note: str | None = None

    def __init__(self) -> None:
        self._pyopenjtalk = importlib.import_module("pyopenjtalk")

    def analyze(self, text: str) -> list[dict[str, Any]]:
        words = self._pyopenjtalk.run_frontend(text)
        return [dict(w) for w in words]

    def to_json(self, analysis: Any) -> dict[str, Any] | None:
        return None

    def reading(self, analysis: Any) -> str | None:
        parts = [
            str(w.get("read") or w.get("string") or "")
            for w in analysis
            if (w.get("pos") or "") not in _OJT_SKIP_POS
        ]
        return _kana_or_none("".join(parts))


def _probe(analyzer: Analyzer) -> None:
    a = analyzer.analyze("あ")
    analyzer.to_json(a)
    analyzer.reading(a)


def build_analyzer(kind: str = "auto") -> Analyzer:
    """Create the analyzer ``kind`` (one of :data:`ANALYZER_KINDS`).

    ``hojo_text`` / ``pyopenjtalk`` raise RuntimeError when not usable. ``auto`` tries
    ``hojo_text`` (import + one probe analysis) and falls back to ``simple``.
    """
    if kind == "simple":
        return SimpleAnalyzer()
    if kind in ("hojo_text", "auto"):
        try:
            hojo = HojoTextAnalyzer()
            _probe(hojo)
            return hojo
        except Exception as exc:
            msg = f"hojo_text analyzer is not usable: {type(exc).__name__}: {exc}"
            if kind == "hojo_text":
                raise RuntimeError(msg) from exc
            logger.warning("{}; falling back to the simple analyzer (no text_analysis)", msg)
            return SimpleAnalyzer(note=msg)
    if kind == "pyopenjtalk":
        try:
            ojt = OpenJTalkAnalyzer()
            _probe(ojt)
            return ojt
        except Exception as exc:
            raise RuntimeError(
                f"pyopenjtalk analyzer is not usable: {type(exc).__name__}: {exc}"
            ) from exc
    raise ValueError(f"unknown analyzer {kind!r}; expected one of {ANALYZER_KINDS}")


def analyzer_reading_fn(analyzer: Analyzer) -> Callable[[str], str | None]:
    """``text -> reading`` with ``analyzer`` (``None`` when the analysis fails)."""

    def reading(text: str) -> str | None:
        try:
            return analyzer.reading(analyzer.analyze(text))
        except Exception as exc:
            logger.debug("reading failed for {!r}: {}", text, exc)
            return None

    return reading


# -- config / stage ------------------------------------------------------------------


def _opt_float(name: str, value: Any) -> float | None:
    if value is None:
        return None
    v = float(value)
    if v <= 0:
        raise ValueError(f"{name} must be > 0 or null, got {value!r}")
    return v


@dataclass
class TextConfig:
    """``text`` section of the pipeline YAML."""

    enabled: bool = True
    analyzer: str = "auto"
    max_seconds_per_char: float | None = DEFAULT_MAX_SECONDS_PER_CHAR
    min_seconds_per_char: float | None = DEFAULT_MIN_SECONDS_PER_CHAR
    min_chars_for_ratio: int = 3
    length_unit: str = "chars"
    #: ``ja`` / ``en`` / ``zh`` for every item of the source; ``None`` = the source's
    #: ``meta["language"]`` (Japanese when absent).
    language: str | None = None

    def __post_init__(self) -> None:
        if self.language is not None:
            self.language = normalize_language(self.language)
        if self.analyzer not in ANALYZER_KINDS:
            raise ValueError(
                f"text.analyzer must be one of {ANALYZER_KINDS}, got {self.analyzer!r}"
            )
        if self.length_unit not in LENGTH_UNITS:
            raise ValueError(
                f"text.length_unit must be one of {LENGTH_UNITS}, got {self.length_unit!r}"
            )
        self.max_seconds_per_char = _opt_float("max_seconds_per_char", self.max_seconds_per_char)
        self.min_seconds_per_char = _opt_float("min_seconds_per_char", self.min_seconds_per_char)
        self.min_chars_for_ratio = int(self.min_chars_for_ratio)
        self.enabled = bool(self.enabled)

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> TextConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown text config keys: {unknown}; known: {sorted(known)}")
        return cls(**dict(d))


class TextStage:
    """See the module docstring. ``name = "text"``."""

    name = "text"

    def __init__(
        self, config: TextConfig | Mapping[str, Any], *, analyzer: Analyzer | None = None
    ) -> None:
        self.config = config if isinstance(config, TextConfig) else TextConfig.from_mapping(config)
        self._analyzer = analyzer
        self.timings: dict[str, float] = {"text": 0.0}

    @property
    def analyzer(self) -> Analyzer:
        """The analyzer (built from ``config.analyzer`` on first use when not injected)."""
        if self._analyzer is None:
            self._analyzer = build_analyzer(self.config.analyzer)
        return self._analyzer

    def process(self, items: Sequence[Item]) -> None:
        if not self.config.enabled or not items:
            return
        t0 = time.perf_counter()
        for item in items:
            self._process_one(item)
        self.timings["text"] += time.perf_counter() - t0

    def _process_one(self, item: Item) -> None:
        cfg = self.config
        text = item.text
        if not unicodedata.normalize("NFKC", text).strip():
            item.reject(self.name, "empty_text")
            return
        num_chars = count_chars(text)
        if num_chars == 0:
            item.reject(self.name, "no_lexical_content")
            return

        language = item_language(item.meta, cfg.language)
        item.meta["language"] = language
        if language != DEFAULT_LANGUAGE:
            self._process_raw(item, language, num_chars)
            return

        analyzer = self.analyzer  # built on the first Japanese item only
        item.set_metric(self.name, "analyzer", analyzer.name)
        try:
            analysis = analyzer.analyze(text)
            text_analysis = analyzer.to_json(analysis)
            reading = analyzer.reading(analysis)
        except Exception as exc:
            item.reject(
                self.name,
                "analysis_failed",
                analyzer=analyzer.name,
                error=f"{type(exc).__name__}: {exc}",
            )
            return
        item.text_analysis = text_analysis
        item.reading = reading
        item.set_metric(self.name, "has_reading", reading is not None)
        if reading == "":
            item.reject(self.name, "no_lexical_content", analyzer=analyzer.name, empty_reading=True)
            return

        unit = cfg.length_unit if (cfg.length_unit == "chars" or reading is not None) else "chars"
        n = num_chars if unit == "chars" else len(reading or "")
        if not self._length_ok(item, n, unit):
            return

        detail: dict[str, Any] = {"analyzer": analyzer.name, "has_reading": reading is not None}
        note = getattr(analyzer, "note", None)
        if note:
            detail["analyzer_note"] = note
        item.accept(self.name, **detail)

    def _length_ok(self, item: Item, n: int, unit: str) -> bool:
        """Seconds-per-character check; rejects and returns False on a mismatch."""
        cfg = self.config
        item.set_metric(self.name, "num_chars", n)
        item.set_metric(self.name, "length_unit", unit)
        duration = item.duration
        if n >= cfg.min_chars_for_ratio and duration > 0:
            spc = duration / n
            item.set_metric(self.name, "seconds_per_char", spc)
            bound = None
            if cfg.max_seconds_per_char is not None and spc > cfg.max_seconds_per_char:
                bound, limit = "max", cfg.max_seconds_per_char
            elif cfg.min_seconds_per_char is not None and spc < cfg.min_seconds_per_char:
                bound, limit = "min", cfg.min_seconds_per_char
            if bound is not None:
                item.reject(
                    self.name,
                    "text_audio_length_mismatch",
                    seconds_per_char=spc,
                    bound=bound,
                    limit=limit,
                    num_chars=n,
                    length_unit=unit,
                    duration=duration,
                )
                return False
        return True

    def _process_raw(self, item: Item, language: str, num_chars: int) -> None:
        """English / Chinese: no analyzer; keep the upstream raw text (module doc)."""
        rendered = upstream_raw_text(item.text)
        item.text_analysis = None
        item.reading = None
        item.text_rendered = rendered
        item.frontend_id = raw_frontend_id(language)
        item.set_metric(self.name, "analyzer", "raw")
        item.set_metric(self.name, "language", language)
        item.set_metric(self.name, "has_reading", False)
        if not self._length_ok(item, num_chars, "chars"):
            return
        item.accept(self.name, analyzer="raw", language=language, frontend_id=item.frontend_id)
