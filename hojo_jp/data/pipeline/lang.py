"""Per-language text handling for non-Japanese (replay) data: English and Chinese.

Japanese goes through Mecari (:mod:`hojo_jp.text`, style D) and is rendered at training time
from the stored ``analysis``. English and Chinese must *not* go through Mecari: the model
already reads them from the raw text it was trained on. For them the text stage stores a
pre-rendered ``text_rendered`` and a ``frontend_id`` (``upstream-raw-<lang>-r1``), which
``hojo_jp.train.datasets.render_row`` uses as is.

Upstream normalization (read 2026-12-17): the public inference paths do nothing but
``str(text).strip()`` before tokenizing (``model/engine.py`` ``_generate``,
``model/api.py``, ``utils/infer_qwtts_rvq.py`` ``generate_voice_clone``; the prompt is
``"...text input:\\n" + text + "\\n..."`` and ``OnlineWavTtsModel._tokenize_text`` encodes
it without special tokens). No NFKC, no case folding, punctuation kept (full-width Chinese
punctuation stays full-width). :func:`upstream_raw_text` does the same ``strip`` and in
addition collapses runs of whitespace (newlines, tabs, double spaces) into one space,
which only removes transcript artefacts a user would not type.

The ASR helpers (:func:`normalize_en_words`, :func:`normalize_zh_chars`, :func:`wer`)
are a light agreement check for those languages, aligned with the J1 final evaluation
(``docs/evaluation/j1-final.md`` sec. 4: English = Seed-TTS-eval style lower case without
punctuation, apostrophes inside words kept; Chinese = characters without punctuation;
traditional -> simplified only on request, with ``zhconv``).
"""

from __future__ import annotations

import importlib
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = [
    "DEFAULT_LANGUAGE",
    "LANGUAGES",
    "RAW_FRONTEND_REVISION",
    "item_language",
    "normalize_en_words",
    "normalize_language",
    "normalize_zh_chars",
    "raw_frontend_id",
    "upstream_raw_text",
    "wer",
]

DEFAULT_LANGUAGE = "ja"
LANGUAGES: tuple[str, ...] = ("ja", "en", "zh")
RAW_FRONTEND_REVISION = "r1"

_ALIASES: dict[str, str] = {
    "ja": "ja",
    "jp": "ja",
    "jpn": "ja",
    "japanese": "ja",
    "en": "en",
    "eng": "en",
    "english": "en",
    "zh": "zh",
    "cmn": "zh",
    "zho": "zh",
    "chi": "zh",
    "chinese": "zh",
    "mandarin": "zh",
}


def normalize_language(code: Any) -> str:
    """``"EN"``, ``"en-US"``, ``"zh-CN"``, ``"cmn"`` ... -> ``"en"`` / ``"zh"`` / ``"ja"``.

    Raises ValueError for anything else (a typo must not silently become Japanese).
    """
    s = str(code).strip().lower().replace("_", "-")
    base = s.split("-", 1)[0]
    if s in _ALIASES:
        return _ALIASES[s]
    if base in _ALIASES:
        return _ALIASES[base]
    raise ValueError(f"unknown language {code!r}; expected one of {LANGUAGES}")


def item_language(
    meta: Mapping[str, Any], override: str | None = None, *, strict: bool = False
) -> str:
    """Language of an utterance: ``override`` (config), else ``meta["language"]``, else ja.

    An unknown ``meta["language"]`` label (a source column such as ``"ja-JP-x"``) falls back
    to Japanese unless ``strict``, so the Japanese sources of Phase 2 behave as before.
    An unknown ``override`` always raises (it is a config typo).
    """
    if override is not None:
        return normalize_language(override)
    value = meta.get("language")
    if value is None or str(value).strip() == "":
        return DEFAULT_LANGUAGE
    try:
        return normalize_language(value)
    except ValueError:
        if strict:
            raise
        return DEFAULT_LANGUAGE


def raw_frontend_id(language: str) -> str:
    """Frontend id stored with raw (non-Mecari) text, e.g. ``upstream-raw-en-r1``."""
    lang = normalize_language(language)
    if lang == "ja":
        raise ValueError("Japanese text is rendered by hojo_jp.text (Mecari), not raw")
    return f"upstream-raw-{lang}-{RAW_FRONTEND_REVISION}"


_WS = re.compile(r"\s+")


def upstream_raw_text(text: str) -> str:
    """The text as the upstream inference feeds it to the tokenizer (see module doc)."""
    return _WS.sub(" ", str(text)).strip()


# -- light ASR agreement ---------------------------------------------------------------

_EN_KEEP_APOSTROPHE = re.compile(r"(?<=\w)'(?=\w)")


def normalize_en_words(text: str) -> list[str]:
    """NFKC, lower case, punctuation removed (apostrophes inside words kept), split."""
    s = unicodedata.normalize("NFKC", str(text)).lower().replace("’", "'")
    s = _EN_KEEP_APOSTROPHE.sub("\x00", s)
    out = []
    for ch in s:
        cat = unicodedata.category(ch)[0]
        if ch == "\x00":
            out.append("'")
        elif cat in "PS" or ch == "'":
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out).split()


def _t2s() -> Callable[[str], str] | None:
    try:
        zhconv = importlib.import_module("zhconv")
    except ImportError:
        return None
    convert = zhconv.convert
    return lambda s: str(convert(s, "zh-cn"))


_T2S = _t2s()


def normalize_zh_chars(text: str, *, to_simplified: bool = False) -> str:
    """NFKC, lower case, punctuation / symbols / spaces removed.

    ``to_simplified`` converts traditional -> simplified with ``zhconv`` (ImportError when
    it is not installed: the result must not depend on the machine silently).
    """
    s = unicodedata.normalize("NFKC", str(text)).lower()
    if to_simplified:
        if _T2S is None:
            raise ImportError("zh_to_simplified needs zhconv (pip install zhconv)")
        s = _T2S(s)
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PSZC")


def wer(reference: Sequence[str], hypothesis: Sequence[str]) -> float | None:
    """Word error rate on token lists (``None`` when the reference is empty)."""
    if not reference:
        return None
    from .asr import levenshtein

    return levenshtein(list(reference), list(hypothesis)) / len(reference)
