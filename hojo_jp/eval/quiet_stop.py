"""無音による打ち切り: 生成した音が静かなまま続いたら、停止ヘッドを待たずに止める。

停止ヘッドが働かないとき、モデルは言い終えた後も小さな音（つぶやき・息・残響のような音）を
文字数の上限まで出し続ける（EXP-009 の雑音のある参照、EXP-011・012 の中国語）。
そこで、上流のエンジンが 1 フレーム（80 ms）ずつ返す音を見張り、次の条件で打ち切る。

* 静かなフレーム: そのフレームの RMS（dBFS）が、それまでのいちばん大きいフレームより
  ``rel_db`` 以上小さい。または ``floor_db`` より小さい。
* 発話が始まった後（静かでないフレームが ``min_speech_frames`` 以上あった後）に、
  静かなフレームが ``frames`` 続いたら止める。
* 静かなフレームは、続きが来るまで出さずに溜める。
  * 静かでないフレームが来たら、溜めた分を出してから続ける（文の途中の間はそのまま残る）。
  * 止めるときは、溜めた分のうち先頭の ``keep_frames`` だけを出す（発話の余韻として残す）。
  * 上流が自分で止まったときは、溜めた分を全部出す（出力は打ち切りなしと同じ）。

打ち切ったときは ``metrics`` の ``stop_reason`` を ``quiet_stop_<frame>`` にする。
``stop_at_`` で始まらないので、評価の「停止の失敗」（停止ヘッドが止めなかった割合）には
数えたままになる。打ち切った数は ``quiet_stop`` で別に数える。

文の途中の間（句の切れ目で 0.2〜0.6 秒）で切らないよう、既定の ``frames`` は 10（0.8 秒）。
ストリーミングでは、静かなフレームの間だけ出力が遅れる（音が戻れば溜めた分をすぐ出す）。

このモジュールは numpy と標準ライブラリだけを使う。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, MutableMapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QuietStopConfig:
    """:func:`quiet_stop` の設定。``frames`` 続いた静かなフレームで止める。"""

    rel_db: float = 30.0
    floor_db: float = -60.0
    frames: int = 10
    keep_frames: int = 3
    min_speech_frames: int = 5

    def __post_init__(self) -> None:
        if self.rel_db <= 0:
            raise ValueError("quiet_stop rel_db must be > 0")
        if self.frames < 1:
            raise ValueError("quiet_stop frames must be >= 1")
        if not 0 <= self.keep_frames <= self.frames:
            raise ValueError("quiet_stop keep_frames must be in [0, frames]")
        if self.min_speech_frames < 1:
            raise ValueError("quiet_stop min_speech_frames must be >= 1")

    def describe(self) -> dict[str, Any]:
        return {f"quiet_stop_{k}": v for k, v in asdict(self).items()}


def make_quiet_stop_config(value: Any) -> QuietStopConfig | None:
    """``None`` / ``False`` -> 無効、``True`` -> 既定値、dict -> その値で上書き。"""
    if value is None or value is False:
        return None
    if value is True:
        return QuietStopConfig()
    if isinstance(value, QuietStopConfig):
        return value
    if isinstance(value, dict):
        return QuietStopConfig(**value)
    raise TypeError(f"quiet_stop must be None, bool or a dict, got {type(value).__name__}")


def frame_db(pcm: np.ndarray) -> float:
    """1 フレームの RMS（dBFS）。空なら ``-inf``。"""
    x = np.asarray(pcm, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(x * x)))
    return 20.0 * np.log10(rms) if rms > 0 else float("-inf")


def quiet_stop(
    frames: Iterable[np.ndarray],
    cfg: QuietStopConfig,
    metrics: MutableMapping[str, Any] | None = None,
) -> Iterator[np.ndarray]:
    """``frames``（上流の 1 フレームずつの音）を流し、静かなまま続いたら打ち切る。

    打ち切るときは ``frames`` が generator なら ``close()`` する（上流のエンジンを解放する）。
    """
    stats = metrics if metrics is not None else {}
    stats["quiet_stop"] = 0
    peak = float("-inf")
    speech = 0
    held: list[np.ndarray] = []
    n = 0
    it = iter(frames)
    try:
        for pcm in it:
            n += 1
            db = frame_db(pcm)
            quiet = db < cfg.floor_db or db < peak - cfg.rel_db
            if not quiet:
                peak = max(peak, db)
                speech += 1
                yield from held
                held.clear()
                yield pcm
                continue
            if speech < cfg.min_speech_frames:
                yield pcm  # 発話の前の静かな音は溜めない（初回の音の遅れを増やさない）
                continue
            held.append(pcm)
            if len(held) >= cfg.frames:
                yield from held[: cfg.keep_frames]
                stats["quiet_stop"] = 1
                stats["stop_reason"] = f"quiet_stop_{n}"
                stats["frames"] = n - len(held) + cfg.keep_frames
                return
        yield from held
    finally:
        close = getattr(it, "close", None)
        if close is not None:
            close()


__all__ = ["QuietStopConfig", "frame_db", "make_quiet_stop_config", "quiet_stop"]
