"""Japanese text frontend: Mecari analysis -> saved :class:`Analysis` -> rendered text.

Typical use::

    from hojo_jp.text import analyze, render_tagged

    a = analyze("今日はいい天気ですね。")        # needs pymecari (the 'jp' extra)
    line = a.to_json()                             # save (JSONL) at preprocessing time
    out = render_tagged(Analysis.from_json(line), "D")
    out.text         # "キョ'ーワ/イ'ー/テ'ンキデスネ。"
    out.frontend_id  # store with the data; check at inference with check_frontend_id

Training and inference must both render through :func:`render` / :func:`render_tagged`.
See docs/architecture/frontend.md.
"""

from __future__ import annotations

from . import symbols
from .analysis import (
    SCHEMA_VERSION,
    AccentPhrase,
    Analysis,
    FrontendInfo,
    Override,
    PronPart,
    Token,
    read_jsonl,
    write_jsonl,
)
from .mecari import FrontendUnavailableError, MecariFrontend, analyze, is_available
from .render import (
    FrontendMismatchError,
    MissingReadingError,
    Rendered,
    RenderOptions,
    Style,
    check_frontend_id,
    frontend_id,
    render,
    render_tagged,
)
from .sentences import split_sentences, to_synth_text

__all__ = [
    "SCHEMA_VERSION",
    "AccentPhrase",
    "Analysis",
    "FrontendInfo",
    "FrontendMismatchError",
    "FrontendUnavailableError",
    "MecariFrontend",
    "MissingReadingError",
    "Override",
    "PronPart",
    "RenderOptions",
    "Rendered",
    "Style",
    "Token",
    "analyze",
    "check_frontend_id",
    "frontend_id",
    "is_available",
    "read_jsonl",
    "render",
    "render_tagged",
    "split_sentences",
    "symbols",
    "to_synth_text",
    "write_jsonl",
]
