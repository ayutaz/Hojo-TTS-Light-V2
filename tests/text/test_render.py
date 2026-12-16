"""render(): styles A-F from saved Analysis fixtures (no pymecari needed)."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from hojo_jp.text import (
    Analysis,
    MissingReadingError,
    Override,
    RenderOptions,
    Style,
    render,
    symbols,
)

# --- style D (the recommended one) --------------------------------------------------


def test_d_basic(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["kyou"], "D") == "キョ'ーワ/イ'ー/テ'ンキデスネ。"


def test_d_keeps_question_and_exclamation_marks(handmade: dict[str, Analysis]) -> None:
    # Sentence marks inside the text replace the pause symbol; the final one is kept.
    assert render(handmade["hontou"], "D") == "ホントーニ'?スゴ'イ!シンジラレ'ナイ。"


def test_d_phrase_boundaries_inside_one_token(handmade: dict[str, Analysis]) -> None:
    # "2026" is one token with three accent phrases.
    assert render(handmade["year"], "D") == "ニセ'ン/ニ'ジュー/ロク'ネン"


def test_d_unknown_accent_is_marked(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["unknown"], "D") == "ナガイコトバデス" + symbols.UNKNOWN_ACCENT
    ignore = RenderOptions(unknown_accent="ignore")
    assert render(handmade["unknown"], "D", options=ignore) == "ナガイコトバデス"


def test_d_pause_symbol(handmade: dict[str, Analysis]) -> None:
    a = Analysis.from_dict(
        {
            "schema": 1,
            "text": "はい、そう",
            "normalized_text": "はい、そう",
            "frontend": {"name": "mecari", "model": "prons_pitch"},
            "tokens": [
                {
                    "surface": "はい",
                    "start": 0,
                    "end": 2,
                    "parts": [{"pron": "はい", "phrase": 0, "accent": 1}],
                },
                {
                    "surface": "、",
                    "start": 2,
                    "end": 3,
                    "parts": [{"pron": "sil-m", "special": True}],
                },
                {
                    "surface": "そう",
                    "start": 3,
                    "end": 5,
                    "parts": [{"pron": "そー", "phrase": 1, "accent": 1}],
                },
            ],
        }
    )
    assert render(a, "D") == "ハ'イ|ソ'ー"


def test_d_symbols_are_defined_once() -> None:
    assert symbols.ACCENT == "'"
    assert symbols.PHRASE_BOUNDARY == "/"
    assert symbols.PAUSE == "|"
    assert set(symbols.SENTENCE_MARKS.values()) == {"。", "?", "!"}


def test_final_mark_options(handmade: dict[str, Analysis]) -> None:
    year = handmade["year"]
    assert render(year, "D", options=RenderOptions(final_mark="ensure")).endswith("ネン。")
    kyou = handmade["kyou"]
    assert (
        render(kyou, "D", options=RenderOptions(final_mark="drop"))
        == "キョ'ーワ/イ'ー/テ'ンキデスネ"
    )


# --- other styles -------------------------------------------------------------------


def test_a_is_the_original_text(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["kyou"], "A") == "今日はいい天気ですね。"
    assert render(handmade["symbols"], Style.A) == "！？。、"


def test_b_uses_readings(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["kyou"], "B") == "キョウハイイテンキデスネ。"


def test_b_without_readings_raises(handmade: dict[str, Analysis]) -> None:
    with pytest.raises(MissingReadingError):
        render(handmade["hontou"], "B")


def test_c_pronunciation(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["kyou"], "C") == "キョーワイーテンキデスネ。"
    assert render(handmade["hontou"], "C") == "ホントーニ?スゴイ!シンジラレナイ。"


def test_c_pause_is_a_comma() -> None:
    a = Analysis.from_dict(
        {
            "text": "はい、そう",
            "frontend": {"name": "mecari", "model": "prons_pitch"},
            "tokens": [
                {
                    "surface": "はい",
                    "start": 0,
                    "end": 2,
                    "parts": [{"pron": "はい", "phrase": 0, "accent": 1}],
                },
                {
                    "surface": "、",
                    "start": 2,
                    "end": 3,
                    "parts": [{"pron": "sil-m", "special": True}],
                },
                {
                    "surface": "そう",
                    "start": 3,
                    "end": 5,
                    "parts": [{"pron": "そー", "phrase": 1, "accent": 1}],
                },
            ],
        }
    )
    assert render(a, "C") == "ハイ、ソー"


def test_e_moras(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["kyou"], "E") == "キョ ' ー ワ / イ ' ー / テ ' ン キ デ ス ネ 。"


def test_f_phonemes(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["kyou"], "F") == ("ky o ' o w a / i ' i / t e ' N k i d e s u n e 。")
    assert render(handmade["hontou"], "F") == (
        "h o N t o o n i ' ? s u g o ' i ! sh i N j i r a r e ' n a i 。"
    )


def test_foreign_words(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["english"], "C") == "ハローワールド"
    assert render(handmade["english"], "D") == "ハローワ'ールド"


@pytest.mark.parametrize("style", ["B", "C", "D", "E", "F"])
def test_empty_and_symbol_only_inputs(handmade: dict[str, Analysis], style: str) -> None:
    assert render(handmade["empty"], style) == ""
    assert render(handmade["symbols"], style) == ""


def test_empty_a(handmade: dict[str, Analysis]) -> None:
    assert render(handmade["empty"], "A") == ""


def test_unknown_style(handmade: dict[str, Analysis]) -> None:
    with pytest.raises(ValueError, match="style"):
        render(handmade["kyou"], "Z")


def test_render_is_pure(handmade: dict[str, Analysis]) -> None:
    a = handmade["kyou"]
    before = a.to_dict()
    for style in Style:
        render(a, style)
    assert a.to_dict() == before


# --- overrides ----------------------------------------------------------------------


def test_override_pron_and_accent(handmade: dict[str, Analysis]) -> None:
    a = handmade["kyou"].with_overrides([Override(surface="天気", pron="てんき", accent=0)])
    assert render(a, "D") == "キョ'ーワ/イ'ー/テンキデスネ。"
    # The stored tokens stay as Mecari produced them; overrides are applied at render.
    assert a.tokens == handmade["kyou"].tokens


def test_override_spanning_tokens_joins_one_phrase(handmade: dict[str, Analysis]) -> None:
    a = handmade["kyou"].with_overrides([Override(surface="いい天気", pron="イーテンキ", accent=1)])
    assert render(a, "D") == "キョ'ーワ/イ'ーテンキデスネ。"
    assert render(a, "B") == "キョウハイーテンキデスネ。"  # no reading given -> pron


def test_override_with_reading(handmade: dict[str, Analysis]) -> None:
    a = handmade["kyou"].with_overrides(
        [Override(surface="今日", pron="こんにち", accent=1, reading="こんにち")]
    )
    assert render(a, "D") == "コ'ンニチワ/イ'ー/テ'ンキデスネ。"
    assert render(a, "B") == "コンニチハイイテンキデスネ。"


def test_override_not_on_token_boundary_warns(handmade: dict[str, Analysis]) -> None:
    a = handmade["kyou"].with_overrides([Override(surface="日は", pron="ひわ", accent=0)])
    with pytest.warns(UserWarning, match="日は"):
        out = render(a, "D")
    assert out == "キョ'ーワ/イ'ー/テ'ンキデスネ。"


def test_override_continue_phrase(handmade: dict[str, Analysis]) -> None:
    a = handmade["kyou"].with_overrides(
        [Override(surface="いい", pron="いい", accent=0, phrase_start=False)]
    )
    assert render(a, "D") == "キョ'ーワイイ/テ'ンキデスネ。"


def test_matching_override_does_not_warn(handmade: dict[str, Analysis]) -> None:
    a = handmade["kyou"].with_overrides([Override(surface="ね", pron="ね", accent=0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render(a, "D")


# --- frontend id: training and inference must use the same frontend ---------------------


def test_frontend_id_is_stable_and_specific(handmade: dict[str, Analysis]) -> None:
    from hojo_jp.text import frontend_id

    a = handmade["kyou"]
    fid = frontend_id(a, "D")
    assert fid == frontend_id(Analysis.from_json(a.to_json()), "D")
    assert fid.startswith("mecari-prons_pitch-D-r1+")
    assert fid != frontend_id(a, "C")
    assert fid != frontend_id(a, "D", options=RenderOptions(unknown_accent="ignore"))
    other_model = Analysis.from_dict(
        {**a.to_dict(), "frontend": {**a.frontend.to_dict(), "sha256": "0" * 64}}
    )
    assert fid != frontend_id(other_model, "D")


def test_check_frontend_id(handmade: dict[str, Analysis]) -> None:
    from hojo_jp.text import FrontendMismatchError, check_frontend_id, frontend_id

    a = handmade["kyou"]
    check_frontend_id(frontend_id(a, "D"), frontend_id(a, "D"))
    with pytest.raises(FrontendMismatchError):
        check_frontend_id(frontend_id(a, "D"), frontend_id(a, "C"))


def test_training_and_inference_paths_agree(tmp_path: Path, handmade: dict[str, Analysis]) -> None:
    """Training: save JSONL -> load -> render. Inference: render the analysis directly."""
    from hojo_jp.text import read_jsonl, render_tagged, write_jsonl

    items = [
        a.with_overrides([Override(surface="天気", pron="てんき", accent=0)]) if k == "kyou" else a
        for k, a in handmade.items()
    ]
    path = tmp_path / "train.jsonl"
    write_jsonl(path, items)
    for style in ["A", "C", "D", "E", "F"]:
        train = [render_tagged(a, style) for a in read_jsonl(path)]
        infer = [render_tagged(a, style) for a in items]
        assert train == infer
