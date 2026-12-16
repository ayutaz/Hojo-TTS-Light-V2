"""Character edit distance with alignment (for CER and for failure localization).

The distance equals CuteTTS-jp's ``cer`` DP (plain Levenshtein, unit costs). The
alignment backtrace is what the failure detectors use to tell *where* the errors are
(trailing deletions = truncated sentence end, trailing insertions = extra speech).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

OpKind = Literal["=", "S", "D", "I"]


@dataclass(frozen=True)
class AlignOp:
    kind: OpKind
    ref: str  # "" for insertions
    hyp: str  # "" for deletions


@dataclass(frozen=True)
class CharError:
    distance: int
    substitutions: int
    deletions: int
    insertions: int
    ref_len: int
    hyp_len: int

    @property
    def value(self) -> float | None:
        """CER = distance / len(ref); ``None`` when the reference is empty. May exceed 1."""
        return self.distance / self.ref_len if self.ref_len else None


def edit_distance(ref: str, hyp: str) -> int:
    row = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, hc in enumerate(hyp, 1):
            cur = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, prev + (rc != hc))
            prev = cur
    return row[len(hyp)]


def align(ref: str, hyp: str) -> list[AlignOp]:
    """Minimum-edit alignment. Ties prefer match/substitution, then deletion, then insertion,
    scanning from the end, so errors at the sentence end stay at the end."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, up = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            row[j] = min(up[j] + 1, row[j - 1] + 1, up[j - 1] + (ri != hyp[j - 1]))
    ops: list[AlignOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            kind: OpKind = "=" if ref[i - 1] == hyp[j - 1] else "S"
            ops.append(AlignOp(kind, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(AlignOp("D", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(AlignOp("I", "", hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def char_error(ref: str, hyp: str) -> CharError:
    ops = align(ref, hyp)
    s = sum(op.kind == "S" for op in ops)
    d = sum(op.kind == "D" for op in ops)
    ins = sum(op.kind == "I" for op in ops)
    return CharError(
        distance=s + d + ins,
        substitutions=s,
        deletions=d,
        insertions=ins,
        ref_len=len(ref),
        hyp_len=len(hyp),
    )


def prefix_distances(ref: str, hyp: str) -> tuple[list[int], list[int]]:
    """``(d(ref, hyp[:k]) for k in 0..m, d(ref[:i], hyp) for i in 0..n)``.

    Used to localize edge errors independently of alignment tie-breaking: the extra tail
    is what remains of ``hyp`` after its best-matching prefix, the missing tail is what
    remains of ``ref`` after its best-matching prefix.
    """
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    last_col = [m]
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ri != hyp[j - 1]))
        last_col.append(cur[m])
        prev = cur
    return prev, last_col
