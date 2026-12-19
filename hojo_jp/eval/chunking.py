"""分割合成: 長い入力を文と句の切れ目で分け、塊ごとに合成して無音を挟んでつなぐ。

J1 の学習データは 99.9% が 20 秒未満なので、70〜80 字（23〜28 秒）の文では停止ヘッドが
働かず、文字数の上限まで生成してしまう（step 20,000 の long で読み CER 30.9%）。分割合成は
その対策の評価用オプションで、既定では無効（``max_chars=None`` のとき呼び出し側は何もしない）。

入力は 2 種類:

* D 案（``マ'ドオ/アケル'ト|ツメタイ'/カゼガ/ヘヤ'ニ/ハ'イッテキタ。``）。句の切れ目は ``|``。
* 生テキスト（``窓を開けると、冷たい風が部屋に入ってきた。``）。句の切れ目は ``、`` など。

分け方:

1. 全体が ``max_chars`` 以下なら分けない（入力をそのまま 1 つの塊にする）。
2. 文末（``。？！?!`` など、:data:`hojo_jp.text.symbols.SENTENCE_MARKS`）で文に分ける。
   上限に収まる文は、隣の文と上限まで貪欲に詰めて 1 つの塊にする。
3. 上限を超える文は、句の切れ目（D 案は ``|``、生テキストは ``、，,；;``）で句に分け、
   上限を超えないように貪欲に詰める。句 1 つで上限を超えるときは、それ以上は分けない
   （アクセント句の途中で切ると読みと抑揚が崩れるため）。

文字数は「文字（Unicode の L*）と数字（N*）」だけを数える。D 案の記号 ``' / | #``、
文末記号、読点、括弧、空白は数えない。D 案ではカナの文字数（拗音の小書きも 1 字）になる。

句の切れ目で切った塊の末尾（``clause_end``）は、既定では **何も付けない**（``"none"``）。理由:

* D 案の描画（``hojo_jp.text.render._layout``）は、文の最後にある読点を文末記号にせず
  消す（``_marks(["、"]) == ""``）。つまり「雪の降る夜に、」を単独で D 案にすると
  ``ユキノ/フ'ル/ヨ'ルニ`` になり、末尾に ``|`` も ``。`` も付かない。分けた塊を
  「その部分だけを frontend に通したときの入力」と同じ形にしておくと、学習と推論の
  表記が食い違わない（AGENTS.md の R-045/R-062 の罠）。
* 末尾の ``|`` は描画が出さない形なので、学習データに一度も現れない（分布の外）。
* ``。`` を補うと、文の途中の句に文末の下降調と文末の引き延ばしを付けることを
  モデルに指示することになる。「〜ので」「〜が」「〜て」のような続く句は、語そのものが
  続きを示すので、記号なしの方が句末らしい抑揚になると見込む。
* 生テキストも同じ規則（末尾の ``、`` を消す）にして、D と raw の条件で塊の形を揃える。

一方、学習データの大半（ローカルで確かめられた JSUT では 99.6%）は ``。`` で終わるので、
停止ヘッドは ``。`` の後で止まる方を多く学んでいる。停止のしやすさを優先したいときは
``clause_end="period"``、記号を残すときは ``"keep"`` を選べる（docs/evaluation/chunked-synthesis.md）。

塊の間には無音を挟む（文の切れ目は ``sentence_gap_s``、句の切れ目は ``clause_gap_s``）。
学習では発話の後に 0.48 秒の無音（``pad_silence_frames: 6``）を置いてから止めているので、
塊の末尾にはもともと無音が付くことが多い。既定の値はそれを見込んで短くしてある。

このモジュールは numpy と標準ライブラリだけを使う（adapter を軽く import できるように）。
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from hojo_jp.text import symbols

ClauseEnd = Literal["none", "period", "keep"]
TextFormat = Literal["auto", "D", "raw"]
Boundary = Literal["sentence", "clause", "end"]

CLAUSE_ENDS: tuple[str, ...] = ("none", "period", "keep")
TEXT_FORMATS: tuple[str, ...] = ("auto", "D", "raw")

#: 文末記号（``。．.｡？?！!``）。
SENTENCE_END_CHARS: frozenset[str] = frozenset(symbols.SENTENCE_MARKS)
#: 閉じ括弧・引用符。直前の文末記号では文を切らない。
CLOSING_CHARS: frozenset[str] = frozenset('」』）)］]】〉》〕”"’')
#: 句の切れ目（D 案）。
PAUSE_D: frozenset[str] = frozenset(symbols.PAUSE)
#: 句の切れ目（生テキスト）。
PAUSE_RAW: frozenset[str] = frozenset("、，,；;")
#: D 案だけに現れる記号（自動判定に使う）。
D_MARKERS: frozenset[str] = frozenset(
    symbols.ACCENT + symbols.PHRASE_BOUNDARY + symbols.PAUSE + symbols.UNKNOWN_ACCENT
)

#: 既定の無音の長さ（秒）。塊の末尾の学習済みの無音（約 0.48 秒）に足される。
DEFAULT_SENTENCE_GAP_S = 0.2
DEFAULT_CLAUSE_GAP_S = 0.0


@dataclass(frozen=True)
class ChunkConfig:
    """分割合成の設定。``max_chars`` は塊 1 つの文字数の上限（:func:`count_chars` で数える）。"""

    max_chars: int
    sentence_gap_s: float = DEFAULT_SENTENCE_GAP_S
    clause_gap_s: float = DEFAULT_CLAUSE_GAP_S
    clause_end: ClauseEnd = "none"
    text_format: TextFormat = "auto"
    split_words: bool = False  # 生テキストで、上限を超える句を単語の切れ目（空白）でも分ける
    # 上限に収まる文どうしも詰めず、文ごとに 1 つの塊にする（日本語の auto。短い 2 文を 1 つの塊で
    # 合成すると、言い終えた後に止まらない失敗が増える）
    sentence_per_chunk: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.max_chars, bool) or int(self.max_chars) < 1:
            raise ValueError(f"max_chars must be a positive int, got {self.max_chars!r}")
        if self.sentence_gap_s < 0 or self.clause_gap_s < 0:
            raise ValueError("sentence_gap_s / clause_gap_s must be >= 0")
        if self.clause_end not in CLAUSE_ENDS:
            raise ValueError(f"clause_end must be one of {CLAUSE_ENDS}, got {self.clause_end!r}")
        if self.text_format not in TEXT_FORMATS:
            raise ValueError(f"text_format must be one of {TEXT_FORMATS}, got {self.text_format!r}")

    def describe(self) -> dict[str, Any]:
        return {
            "chunk_max_chars": int(self.max_chars),
            "chunk_sentence_gap_s": float(self.sentence_gap_s),
            "chunk_clause_gap_s": float(self.clause_gap_s),
            "chunk_clause_end": self.clause_end,
            "chunk_text_format": self.text_format,
            "chunk_split_words": bool(self.split_words),
            "chunk_sentence_per_chunk": bool(self.sentence_per_chunk),
        }


@dataclass(frozen=True)
class AutoChunkConfig:
    """``chunk_max_chars: auto``: 入力の言語と表記を見て、塊ごとの設定を選ぶ（EXP-013）。

    * D 案・日本語の生テキスト（仮名を含む）: 40 字、句の末尾なし
    * 中国語（漢字が 3 割以上で仮名が無い）: 10 字、句の末尾に ``。``
    * それ以外（英語など空白で区切る言語）: 30 字、単語の切れ目でも分ける、句の末尾なし
    """

    sentence_gap_s: float = DEFAULT_SENTENCE_GAP_S
    clause_gap_s: float = DEFAULT_CLAUSE_GAP_S

    def resolve(self, text: str) -> ChunkConfig:
        lang = guess_language(text)
        preset = AUTO_PRESETS[lang]
        return ChunkConfig(
            sentence_gap_s=self.sentence_gap_s, clause_gap_s=self.clause_gap_s, **preset
        )

    def describe(self) -> dict[str, Any]:
        return {
            "chunk_max_chars": "auto",
            "chunk_sentence_gap_s": float(self.sentence_gap_s),
            "chunk_clause_gap_s": float(self.clause_gap_s),
        }


#: ``auto`` の言語ごとの設定（EXP-013 で決めた値）。
AUTO_PRESETS: dict[str, dict[str, Any]] = {
    "ja": {"max_chars": 40, "clause_end": "none", "split_words": False, "sentence_per_chunk": True},
    "zh": {"max_chars": 10, "clause_end": "period", "split_words": False},
    "en": {"max_chars": 30, "clause_end": "none", "split_words": True},
}


def guess_language(text: str) -> Literal["ja", "zh", "en"]:
    """分割の設定を選ぶための大まかな言語の判定（D 案か仮名を含めば ja、漢字が多ければ zh）。"""
    if detect_format(text) == "D":
        return "ja"
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return "ja"
    if any("\u3040" <= ch <= "\u30ff" for ch in letters):
        return "ja"
    han = sum(1 for ch in letters if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf")
    return "zh" if han >= 0.3 * len(letters) else "en"


def make_chunk_config(
    max_chars: int | str | None,
    *,
    sentence_gap_s: float = DEFAULT_SENTENCE_GAP_S,
    clause_gap_s: float = DEFAULT_CLAUSE_GAP_S,
    clause_end: str = "none",
    text_format: str = "auto",
    split_words: bool = False,
) -> ChunkConfig | AutoChunkConfig | None:
    """``max_chars`` が ``None``（または 0 以下）なら ``None``（分割しない）。

    ``"auto"`` なら :class:`AutoChunkConfig`（入力ごとに言語を見て設定を選ぶ。``clause_end`` /
    ``split_words`` は使わない）。
    """
    if isinstance(max_chars, str) and max_chars.strip().lower() == "auto":
        return AutoChunkConfig(
            sentence_gap_s=float(sentence_gap_s), clause_gap_s=float(clause_gap_s)
        )
    if max_chars is None or int(max_chars) <= 0:
        return None
    return ChunkConfig(
        max_chars=int(max_chars),
        sentence_gap_s=float(sentence_gap_s),
        clause_gap_s=float(clause_gap_s),
        clause_end=clause_end,  # type: ignore[arg-type]  # validated in __post_init__
        text_format=text_format,  # type: ignore[arg-type]
        split_words=bool(split_words),
    )


@dataclass(frozen=True)
class TextChunk:
    """分けた塊。``boundary`` は塊の **後ろ** の切れ目（最後の塊は ``"end"``）。"""

    text: str
    boundary: Boundary
    n_chars: int


# --------------------------------------------------------------------------- text


def count_chars(text: str) -> int:
    """文字（L*）と数字（N*）の数。D 案の ``' / | #``、句読点、括弧、空白は数えない。"""
    return sum(1 for ch in text if unicodedata.category(ch)[0] in "LN")


def detect_format(text: str) -> Literal["D", "raw"]:
    """D 案の記号（``' / | #``）を含めば ``"D"``、含まなければ ``"raw"``。"""
    return "D" if any(ch in D_MARKERS for ch in text) else "raw"


def _is_sentence_end(text: str, i: int) -> bool:
    ch = text[i]
    if ch not in SENTENCE_END_CHARS:
        return False
    if ch == ".":  # 3.14 の小数点は文末ではない
        prev = text[i - 1] if i > 0 else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if prev.isdigit() and nxt.isdigit():
            return False
    return True


def split_sentences(text: str) -> list[str]:
    """文末記号（の連続）までを 1 文として分ける。空白は前後を落とす。

    閉じ括弧の直前の文末記号（「行く。」と言った）は、括弧の中の文末なので切らない。
    """
    out: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        if _is_sentence_end(text, i):
            j = i + 1
            while j < n and text[j] in SENTENCE_END_CHARS:
                j += 1
            if j < n and text[j] in CLOSING_CHARS:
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


def _split_clauses(sentence: str, pauses: frozenset[str]) -> list[str]:
    """句の切れ目の記号までを 1 句とする（記号は左の句の末尾に残す）。"""
    out: list[str] = []
    start = 0
    for i, ch in enumerate(sentence):
        if ch in pauses:
            j = i + 1
            if sentence[start:j].strip():
                out.append(sentence[start:j])
            start = j
    if sentence[start:].strip():
        out.append(sentence[start:])
    return out


def _finish_clause(text: str, pauses: frozenset[str], clause_end: str) -> str:
    """句の切れ目で切った塊の末尾を ``clause_end`` に従って整える。"""
    body = text.rstrip()
    trail = ""
    while body and body[-1] in pauses:
        trail = body[-1] + trail
        body = body[:-1].rstrip()
    if clause_end == "keep":
        return body + trail
    if clause_end == "period":
        # 英語など（最後の文字が ASCII）は "."、それ以外（日本語・中国語）は "。"
        last = body[-1:]
        return body + ("." if last.isascii() and last.isalnum() else symbols.DEFAULT_FINAL_MARK)
    return body


#: 英語でこの語の直後では切らない（冠詞・前置詞・接続詞・所有格など、後ろの語と結びつく語）。
NO_BREAK_AFTER: frozenset[str] = frozenset(
    "a an the to of in on at by for from with into onto about over under and or but nor "
    "so as than that which who whose my your his her its our their this these those "
    "is are was were be been will would can could should may might must has have had "
    "not very more most some any each every no "
    "along across through behind between toward towards around near after before "
    "until because when while if since though although where whereas unless".split()
)


#: 英語でこの語の前は切りやすい（従属接続詞・前置詞・to 不定詞・関係詞）。
BREAK_BEFORE: frozenset[str] = frozenset(
    "until because when while if since though although where whereas unless after before "
    "but so to with without for from in on at into along across through behind "
    "between toward towards around near during which who that as".split()
)
#: :data:`BREAK_BEFORE` の語の前で切るときに、目標からの距離（字数）を割り引く量。
BREAK_BEFORE_BONUS = 12.0


def _split_words(clause: str, max_chars: int) -> list[str]:
    """空白で区切った単語の句を、長さがほぼ均等な ``ceil(字数 / max_chars)`` 個に分ける。

    切る位置は目標の位置にいちばん近い単語の後ろ。ただし :data:`NO_BREAK_AFTER` の語の
    直後は避ける（避けられないときだけ使う）。英語など空白で区切る言語用。
    """
    words = clause.split()
    total = count_chars(clause)
    parts = -(-total // max_chars)
    if len(words) <= 1 or parts <= 1:
        return [clause]
    cum: list[int] = []
    acc = 0
    for w in words:
        acc += count_chars(w)
        cum.append(acc)
    cuts: list[int] = []  # 単語 i の後ろで切る（i は 0 始まり、最後の単語は除く）
    for j in range(1, parts):
        target = total * j / parts
        lo = cuts[-1] + 1 if cuts else 0
        cands = range(lo, len(words) - 1)
        if not cands:
            break

        def cost(i: int, target: float = target) -> float:
            # 目標からの距離（字数）。結びつく語の直後は避け、接続詞・前置詞の前を選びやすくする
            here = words[i].lower().strip(".,;:!?\"'")
            nxt = words[i + 1].lower().strip(".,;:!?\"'")
            penalty = 100.0 if here in NO_BREAK_AFTER else 0.0
            bonus = BREAK_BEFORE_BONUS if nxt in BREAK_BEFORE else 0.0
            return abs(cum[i] - target) + penalty - bonus

        cuts.append(min(cands, key=cost))
    out: list[str] = []
    start = 0
    for i in cuts:
        out.append(" ".join(words[start : i + 1]))
        start = i + 1
    out.append(" ".join(words[start:]))
    return out


def _pack(pieces: Sequence[str], max_chars: int) -> list[str]:
    """隣り合う断片を ``max_chars`` を超えないように貪欲に詰める（1 つで超える断片はそのまま）。"""
    out: list[str] = []
    acc = ""
    for piece in pieces:
        if acc and count_chars(acc + piece) > max_chars:
            out.append(acc)
            acc = piece
        else:
            acc += piece
    if acc:
        out.append(acc)
    return out


def split_text(
    text: str,
    max_chars: int,
    *,
    clause_end: str = "none",
    text_format: str = "auto",
    split_words: bool = False,
    sentence_per_chunk: bool = False,
) -> list[TextChunk]:
    """``text`` を ``max_chars`` 字以下の塊に分ける（モジュールの docstring を参照）。

    全体が上限以下なら ``[TextChunk(text, "end", n)]``（入力をそのまま返す）。
    """
    if clause_end not in CLAUSE_ENDS:
        raise ValueError(f"clause_end must be one of {CLAUSE_ENDS}, got {clause_end!r}")
    if text_format not in TEXT_FORMATS:
        raise ValueError(f"text_format must be one of {TEXT_FORMATS}, got {text_format!r}")
    if int(max_chars) < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars!r}")
    total = count_chars(text)
    if total <= max_chars and not sentence_per_chunk:
        return [TextChunk(text, "end", total)]
    fmt = detect_format(text) if text_format == "auto" else text_format
    pauses = PAUSE_D if fmt == "D" else PAUSE_RAW

    # (塊の文字列, 後ろの切れ目) を文ごとに作る。収まる文どうしは詰める。
    pieces: list[tuple[str, Boundary]] = []
    whole: list[str] = []  # 上限に収まる文が続く間、ここにためる

    def flush_whole() -> None:
        for packed in _pack(whole, max_chars):
            pieces.append((packed, "sentence"))
        whole.clear()

    for sentence in split_sentences(text):
        if count_chars(sentence) <= max_chars:
            if sentence_per_chunk:
                flush_whole()
                pieces.append((sentence, "sentence"))
            else:
                whole.append(sentence)
            continue
        flush_whole()
        clauses = _pack(_split_clauses(sentence, pauses), max_chars)
        if split_words and fmt == "raw":
            # 句の切れ目が無く上限を超える句（英語の長い句）は、単語の切れ目でも分ける
            clauses = [
                piece
                for clause in clauses
                for piece in (
                    _split_words(clause, max_chars) if count_chars(clause) > max_chars else [clause]
                )
            ]
        for k, clause in enumerate(clauses):
            if k + 1 < len(clauses):
                pieces.append((_finish_clause(clause, pauses, clause_end), "clause"))
            else:
                pieces.append((clause, "sentence"))
    flush_whole()

    # 句や文の頭の空白（英語の ", because" の後など）は落とす
    chunks = [TextChunk(t.lstrip(), b, count_chars(t)) for t, b in pieces if t.strip()]
    if not chunks:
        return [TextChunk(text, "end", total)]
    last = chunks[-1]
    chunks[-1] = TextChunk(last.text, "end", last.n_chars)
    return chunks


# --------------------------------------------------------------------------- synthesis


def chunk_seed(seed: int | None, index: int) -> int | None:
    """塊 ``index`` の seed。最初の塊は ``seed`` のまま（分けない文の結果と一致させる）。

    2 つ目以降は ``seed`` から決まる別の値にする（隣の文の seed ``seed+1`` とは重ならない）。
    ``None`` は ``None``（RNG に触らない）。
    """
    if seed is None:
        return None
    if index == 0:
        return int(seed)
    return (int(seed) + 1_000_003 * int(index)) % (2**31 - 1)


def concat_with_gaps(
    wavs: Sequence[np.ndarray],
    chunks: Sequence[TextChunk],
    sample_rate: int,
    *,
    sentence_gap_s: float,
    clause_gap_s: float,
) -> np.ndarray:
    """塊の音声を、切れ目の種類に応じた長さの無音を挟んでつなぐ。"""
    if len(wavs) != len(chunks):
        raise ValueError("wavs and chunks differ in length")
    parts: list[np.ndarray] = []
    for k, (wav, chunk) in enumerate(zip(wavs, chunks, strict=True)):
        parts.append(np.asarray(wav, dtype=np.float32).reshape(-1))
        if k + 1 < len(chunks):
            gap = sentence_gap_s if chunk.boundary == "sentence" else clause_gap_s
            n = int(round(gap * sample_rate))
            if n > 0:
                parts.append(np.zeros(n, dtype=np.float32))
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32, copy=False)


def merge_chunk_infos(
    chunks: Sequence[TextChunk],
    infos: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int | None],
    durations_s: Sequence[float],
) -> dict[str, Any]:
    """塊ごとの info を 1 つにまとめる。

    * ``stop_reason``: 全部の塊が止まった（``stop_at_*``）なら最後の塊のもの。止まらなかった
      塊があれば、その最初の塊のもの（``summarize`` の ``stop_fail_rate`` は文単位で数える）。
    * ``frames``: 合計。
    * ``chunk_stop_fail``: 止まらなかった塊の数。``chunks``: 塊ごとの text・info・seed・長さ。
    """
    per: list[dict[str, Any]] = []
    for chunk, info, seed, dur in zip(chunks, infos, seeds, durations_s, strict=True):
        per.append(
            {
                "text": chunk.text,
                "boundary": chunk.boundary,
                "n_chars": chunk.n_chars,
                "seed": seed,
                "duration_s": float(dur),
                **dict(info),
            }
        )
    reasons = [str(i.get("stop_reason")) for i in infos if "stop_reason" in i]
    out: dict[str, Any] = {}
    if reasons:
        failed = [r for r in reasons if not r.startswith("stop_at")]
        out["stop_reason"] = failed[0] if failed else reasons[-1]
        out["chunk_stop_fail"] = len(failed)
    frames = [i["frames"] for i in infos if isinstance(i.get("frames"), (int, np.integer))]
    if frames:
        out["frames"] = int(sum(frames))
    out["n_chunks"] = len(chunks)
    out["chunks"] = per
    return out


#: ``(text, seed) -> (wav, sample_rate, info)``: 1 つの塊を合成する関数。
SynthesizeOne = Callable[[str, int | None], tuple[np.ndarray, int, Mapping[str, Any]]]


def synthesize_in_chunks(
    synthesize_one: SynthesizeOne,
    text: str,
    seed: int | None,
    config: ChunkConfig | AutoChunkConfig,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """``text`` を分け、塊ごとに ``synthesize_one`` を呼んで音声をつなぐ。

    ``config`` が :class:`AutoChunkConfig` なら、``text`` の言語で設定を選んでから分ける。

    塊はどれも同じ参照音声で合成する（参照音声は ``synthesize_one`` が閉じ込めて持つ）。
    seed は :func:`chunk_seed`。塊の合成で例外が出たら、そのまま上に投げる（文の失敗）。
    """
    if isinstance(config, AutoChunkConfig):
        config = config.resolve(text)
    chunks = split_text(
        text,
        config.max_chars,
        clause_end=config.clause_end,
        text_format=config.text_format,
        split_words=config.split_words,
        sentence_per_chunk=config.sentence_per_chunk,
    )
    wavs: list[np.ndarray] = []
    infos: list[Mapping[str, Any]] = []
    seeds: list[int | None] = []
    durs: list[float] = []
    sr = 0
    for k, chunk in enumerate(chunks):
        s = chunk_seed(seed, k)
        wav, rate, info = synthesize_one(chunk.text, s)
        if sr and rate != sr:
            raise ValueError(f"sample rate changed between chunks: {sr} -> {rate}")
        sr = int(rate)
        w = np.asarray(wav, dtype=np.float32).reshape(-1)
        wavs.append(w)
        infos.append(info)
        seeds.append(s)
        durs.append(len(w) / sr if sr else 0.0)
    joined = concat_with_gaps(
        wavs,
        chunks,
        sr,
        sentence_gap_s=config.sentence_gap_s,
        clause_gap_s=config.clause_gap_s,
    )
    return joined, sr, merge_chunk_infos(chunks, infos, seeds=seeds, durations_s=durs)


__all__ = [
    "CLAUSE_ENDS",
    "TEXT_FORMATS",
    "ChunkConfig",
    "TextChunk",
    "chunk_seed",
    "concat_with_gaps",
    "count_chars",
    "detect_format",
    "make_chunk_config",
    "merge_chunk_infos",
    "split_sentences",
    "split_text",
    "synthesize_in_chunks",
]
