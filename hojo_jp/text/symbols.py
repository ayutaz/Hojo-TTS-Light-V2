"""The symbol set of the rendered text styles (style D in particular).

This module is the single place where the symbols are defined. Training data and
inference input are both produced by :func:`hojo_jp.text.render`, which only uses the
constants below. Changing any of them changes the model input: bump
:data:`RENDER_VERSION` and re-render the training data when you do.

Style D (recommended): katakana pronunciation with

========== =========================================================================
``'``      after the accent nucleus mora (the last high mora before the fall).
           Heiban (flat) phrases have no mark.
``/``      accent phrase boundary without a pause.
``|``      pause inside the sentence (``、`` / Mecari ``sil-*``).
``。?!``   sentence marks from the original text (``。．.`` -> ``。``, ``？`` -> ``?``,
           ``！`` -> ``!``). They replace ``|`` when the pause is at a sentence mark,
           and the final one ends the text.
``#``      after a phrase whose accent Mecari could not determine
           (``RenderOptions(unknown_accent="ignore")`` drops it).
========== =========================================================================

Example: ``今日はいい天気ですね。`` -> ``キョ'ーワ/イ'ー/テ'ンキデスネ。``
"""

from __future__ import annotations

from typing import Final

#: Version of the rendering rules. Store it with rendered data; bump it on any change.
RENDER_VERSION: Final = "1"

#: After the accent nucleus mora.
ACCENT: Final = "'"
#: Between accent phrases without a pause.
PHRASE_BOUNDARY: Final = "/"
#: Pause inside a sentence (style D, E, F).
PAUSE: Final = "|"
#: Pause inside a sentence in the kana-only styles (B, C).
PAUSE_KANA: Final = "、"
#: After a phrase whose accent is unknown.
UNKNOWN_ACCENT: Final = "#"
#: Separator between moras (style E) and phonemes (style F).
UNIT_SEPARATOR: Final = " "

#: Sentence marks in the input -> the mark written in the output.
SENTENCE_MARKS: Final[dict[str, str]] = {
    "。": "。",
    "．": "。",
    ".": "。",
    "｡": "。",
    "？": "?",
    "?": "?",
    "！": "!",
    "!": "!",
}
#: Mark added by ``RenderOptions(final_mark="ensure")`` when the text has none.
DEFAULT_FINAL_MARK: Final = "。"

#: Characters that make a token a pause (in addition to Mecari's ``sil-*`` / ``*``).
#: A token whose surface consists only of these characters (and spaces) is a pause.
PAUSE_CHARS: Final = frozenset("、，,；;：:…‥") | frozenset(SENTENCE_MARKS)

#: Characters treated as a long vowel when they follow a kana (normalized to ``ー``).
LONG_VOWEL_VARIANTS: Final = frozenset("ー〜~－-−‐‑―─ｰ")
LONG_VOWEL: Final = "ー"
