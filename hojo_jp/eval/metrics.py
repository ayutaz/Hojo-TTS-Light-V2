"""Per-row text metrics (one synthesized sentence vs. its ASR transcripts).

Column names follow CuteTTS-jp's ``metrics.json`` rows so the two can be merged:

* ``cer``          -- CuteTTS normalize (NFKC + fixed class, ``ー`` removed), Levenshtein / len(ref)
* ``cer_numeric``  -- same after ``to_arabic_numerals`` on both sides
* ``cer_reading``  -- both sides through the reading converter (CuteTTS: pyopenjtalk
  ``reading_form``) then the same CER. **The CuteTTS-jp "読みCER" (30.94 / 13.38 / 7.12 / 5.59).**

Additional columns (not in CuteTTS-jp):

* ``cer_std``      -- related-work §5.7 normalization (NFKC, drop ``\\p{P}\\p{S}\\s``)
* ``kana_cer``     -- kana ASR output (e.g. kana-whisper) vs a verified/derived katakana
  reading, both through :func:`normalize_kana`
* ``sub`` / ``del`` / ``ins`` / ``ref_len`` / ``hyp_len`` of the ``cer`` alignment
"""

from __future__ import annotations

from typing import Any

from .cer import char_error
from .reading import ReadingConverter
from .textnorm import normalize_cutetts, normalize_kana, normalize_standard, to_arabic_numerals


def _cer(ref: str, hyp: str) -> float | None:
    return char_error(normalize_cutetts(ref), normalize_cutetts(hyp)).value


def score_text(
    reference: str,
    hypothesis: str,
    *,
    reading: ReadingConverter | None,
    kana_hypothesis: str | None = None,
    reference_kana: str | None = None,
    kana_converter: ReadingConverter | None = None,
) -> dict[str, Any]:
    """Score one hypothesis. ``reading=None`` leaves ``cer_reading`` as ``None``.

    ``reference_kana`` (a verified reading) wins over ``kana_converter(reference)``.
    """
    main = char_error(normalize_cutetts(reference), normalize_cutetts(hypothesis))
    row: dict[str, Any] = {
        "cer": main.value,
        "sub": main.substitutions,
        "del": main.deletions,
        "ins": main.insertions,
        "ref_len": main.ref_len,
        "hyp_len": main.hyp_len,
        "cer_numeric": _cer(to_arabic_numerals(reference), to_arabic_numerals(hypothesis)),
        "cer_std": char_error(normalize_standard(reference), normalize_standard(hypothesis)).value,
        "cer_reading": None,
        "kana_cer": None,
    }
    if reading is not None:
        ref_r = reading(reference)
        row["cer_reading"] = _cer(ref_r, reading(hypothesis)) if ref_r else None
    if kana_hypothesis is not None:
        ref_k = reference_kana
        if ref_k is None and kana_converter is not None:
            ref_k = kana_converter(reference)
        if ref_k:
            row["kana_cer"] = char_error(
                normalize_kana(ref_k), normalize_kana(kana_hypothesis)
            ).value
    return row
