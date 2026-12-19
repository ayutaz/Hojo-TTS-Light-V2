"""hojo_jp.text.sentences: 文ごとに解析する推論用の変換。"""

from __future__ import annotations

import pytest

from hojo_jp.text import is_available, split_sentences, to_synth_text


def test_split_sentences_keeps_quoted_endings() -> None:
    assert split_sentences("やった！ついに合格したよ！本当にうれしい！") == [
        "やった！",
        "ついに合格したよ！",
        "本当にうれしい！",
    ]
    assert split_sentences("「行くよ！」と彼は言った。次の日。") == [
        "「行くよ！」と彼は言った。",
        "次の日。",
    ]
    assert split_sentences("えっ！？そうなの？") == ["えっ！？", "そうなの？"]
    assert split_sentences("  句点が無い文  ") == ["句点が無い文"]
    assert split_sentences("") == []


@pytest.mark.skipif(not is_available(), reason="pymecari が無い")
def test_to_synth_text_keeps_the_exclamation_between_sentences() -> None:
    # 文全体を 1 回で解析すると「ヤッタツイニ…」と「！」が消える（Mecari が ∅ にする）
    out = to_synth_text("やった！ついに試験に合格したよ！")
    assert out.startswith("ヤッタ!")
    assert to_synth_text("今日はいい天気ですね。") == "キョ'ーワ/イ'ー/テ'ンキデスネ。"
