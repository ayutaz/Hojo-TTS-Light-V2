"""Run Mecari (via pymecari) and turn its result into an :class:`Analysis`.

pymecari is optional (``pip install -e '.[jp]'``, Python >= 3.11, see
docs/architecture/frontend.md). This module imports it lazily, so ``hojo_jp.text`` and
:func:`hojo_jp.text.render` work without it.

Models are taken from pymecari's cache (``PYMECARI_CACHE_DIR``; ``PYMECARI_OFFLINE=1``
forbids downloads) or from ``model_path``.
"""

from __future__ import annotations

import hashlib
import threading
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .analysis import Analysis, FrontendInfo, Override, PronPart, Token

__all__ = ["FrontendUnavailableError", "MecariFrontend", "analyze", "is_available"]

DEFAULT_MODEL = "prons_pitch"
READINGS_MODEL = "readings"


class FrontendUnavailableError(ImportError):
    """pymecari (or its native library) is not available."""


def _import_pymecari() -> Any:
    try:
        import pymecari
    except ImportError as exc:
        raise FrontendUnavailableError(
            "pymecari is not installed. Install the 'jp' extra (Python >= 3.11) or build "
            "pymecari from source; see docs/architecture/frontend.md"
        ) from exc
    return pymecari


def is_available() -> bool:
    """True if pymecari can be imported (the model may still be missing)."""
    try:
        _import_pymecari()
    except FrontendUnavailableError:
        return False
    return True


def preclean(text: str) -> str:
    """Minimal cleanup before Mecari: control / format characters -> spaces.

    One character is replaced by one character, so offsets in the result are offsets in
    the original text. Everything else (numbers, symbols, width) is left to Mecari.
    """
    return "".join(" " if unicodedata.category(c) in ("Cc", "Cf") else c for c in text)


def _sha256(path: str | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _convert_tokens(result: Any) -> list[Token]:
    """pymecari AnalysisResult -> tokens, numbering accent phrases like pymecari does."""
    tokens: list[Token] = []
    current: int | None = None
    counter = -1
    for t in result.tokens:
        parts: list[PronPart] = []
        for p in t.pron_parts:
            pron = str(p.pron)
            if pron.startswith("sil") or pron == "*":  # pause: closes the phrase
                parts.append(PronPart(pron=pron, special=True))
                current = None
                continue
            if p.is_special or not pron or pron == "∅":
                parts.append(PronPart(pron=pron, special=True))
                continue
            if (p.has_accent and p.phrase_start) or current is None:
                counter += 1
                current = counter
            accent = int(p.accent_type) if p.has_accent and p.accent_type is not None else None
            parts.append(PronPart(pron=pron, phrase=current, accent=accent))
        tokens.append(
            Token(
                surface=str(t.surface),
                start=int(t.start),
                end=int(t.end),
                parts=tuple(parts),
                semiotic=t.semiotic_type if t.is_semiotic else None,
                foreign=any(p.is_foreign_script for p in t.pron_parts),
            )
        )
    return tokens


def _attach_readings(tokens: list[Token], readings: Sequence[Any]) -> list[Token]:
    """Attach readings from the ``readings`` model, aligning the two token lists by span.

    Where the two models segment differently, the reading of the whole span goes to the
    first token of the span that has speech (the others get ``""``).
    """
    out: list[Token] = []
    i = j = 0
    n, r = len(tokens), len(readings)
    while i < n:
        group = [i]
        rgroup: list[Any] = []
        end = tokens[i].end
        changed = True
        while changed:
            changed = False
            while j < r and readings[j].start < end:
                rgroup.append(readings[j])
                end = max(end, int(readings[j].end))
                j += 1
                changed = True
            while group[-1] + 1 < n and tokens[group[-1] + 1].start < end:
                group.append(group[-1] + 1)
                end = max(end, tokens[group[-1]].end)
                changed = True
        reading = "".join(str(x.pron) for x in rgroup)
        given = False
        for k in group:
            t = tokens[k]
            if t.has_speech and not given:
                out.append(replace(t, reading=reading))
                given = True
            else:
                out.append(replace(t, reading=""))
        i = group[-1] + 1
    return out


class MecariFrontend:
    """Mecari analyzers (``prons_pitch``, and ``readings`` for style B) bound to a model.

    Create one and reuse it: loading a model takes about 0.5-1 s. Thread-safe.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        readings: bool = False,
        model_path: str | None = None,
        readings_model_path: str | None = None,
        offline: bool | None = None,
    ) -> None:
        pm = _import_pymecari()
        self._pm = pm
        self.analyzer = pm.Analyzer(model, model_path=model_path, offline=offline)
        self.readings_analyzer = (
            pm.Analyzer(READINGS_MODEL, model_path=readings_model_path, offline=offline)
            if readings
            else None
        )
        info = self.analyzer.model_info
        rinfo = self.readings_analyzer.model_info if self.readings_analyzer else None
        self.info = FrontendInfo(
            name="mecari",
            model=str(info.name),
            release=str(info.release),
            sha256=info.sha256 or _sha256(info.path),
            binding="pymecari",
            binding_version=str(getattr(pm, "__version__", "unknown")),
            readings_model=str(rinfo.name) if rinfo else None,
            readings_sha256=(rinfo.sha256 or _sha256(rinfo.path)) if rinfo else None,
        )

    def analyze(
        self, text: str, *, overrides: Iterable[Override] = (), utt_id: str | None = None
    ) -> Analysis:
        """Analyze one text (any length; empty is fine)."""
        cleaned = preclean(text)
        result = self.analyzer.analyze(cleaned)
        tokens = _convert_tokens(result)
        if self.readings_analyzer is not None:
            tokens = _attach_readings(tokens, self.readings_analyzer.analyze(cleaned).tokens)
        return Analysis(
            text=text,
            normalized_text=str(result.normalized_text),
            tokens=tuple(tokens),
            frontend=self.info,
            overrides=tuple(overrides),
            utt_id=utt_id,
        )

    def close(self) -> None:
        self.analyzer.close()
        if self.readings_analyzer is not None:
            self.readings_analyzer.close()

    def __enter__(self) -> MecariFrontend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


_default: MecariFrontend | None = None
_default_lock = threading.Lock()


def _default_frontend() -> MecariFrontend:
    global _default
    with _default_lock:
        if _default is None:
            _default = MecariFrontend()
        return _default


def analyze(
    text: str,
    *,
    overrides: Iterable[Override] = (),
    utt_id: str | None = None,
    frontend: MecariFrontend | None = None,
) -> Analysis:
    """Analyze ``text`` with Mecari ``prons_pitch`` (a shared frontend unless given)."""
    fe = frontend or _default_frontend()
    return fe.analyze(text, overrides=overrides, utt_id=utt_id)
