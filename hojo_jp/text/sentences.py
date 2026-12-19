"""推論用: 原文を文ごとに Mecari で解析して、合成に渡す表記（D 案など）にする。

文全体を 1 回で解析すると、Mecari は文中の「！」「？」を読まない記号（∅）とし、アクセント句も
区切らないことがある（「やった！ついに」→「ヤッタツイニ」）。文末記号で先に分けてから解析すると、
文ごとに「ヤッタ!」「ツ'イニ…」となる。文の中の解析は、文全体を解析したときと同じ。
"""

from __future__ import annotations

from .mecari import analyze
from .render import Style, render_tagged

SENTENCE_END = "。．！？!?"
CLOSING = "」』）)】〕〉》\"'”’"


def split_sentences(text: str) -> list[str]:
    """文末記号（の連続）までを 1 文とする。閉じ括弧の直前の文末記号では切らない。前後の空白は落とす。"""
    out: list[str] = []
    start = i = 0
    n = len(text)
    while i < n:
        if text[i] in SENTENCE_END:
            j = i + 1
            while j < n and text[j] in SENTENCE_END:
                j += 1
            if j < n and text[j] in CLOSING:
                # 括弧の中の文末（「行くよ！」と言った）では切らない
                i = j
                continue
            piece = text[start:j].strip()
            if piece:
                out.append(piece)
            start = i = j
            continue
        i += 1
    rest = text[start:].strip()
    if rest:
        out.append(rest)
    return out


def to_synth_text(text: str, style: Style = "D") -> str:
    """``text`` を文ごとに解析して ``style`` の表記にし、つないで返す。"""
    return "".join(render_tagged(analyze(s), style).text for s in split_sentences(text))
