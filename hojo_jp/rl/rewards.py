"""Rewards and group-relative advantages of Stop-Aware GROW (paper sec. 2.5, Eq. 5-12).

Everything here is pure (numpy / python) so it can be tested without a model:

* :func:`score_units` aligns the reference reading with the ASR reading (character units, the
  Japanese counterpart of the paper's "characters for Chinese") and returns the tail counts.
* :func:`candidate_reward` turns one candidate into ``R_cer`` (Eq. 5), ``R_sim`` (Eq. 6) and
  ``R_end`` (Eq. 9-11 and the reward line under Eq. 11), plus the frame-level stop target.
* :func:`group_advantages` normalises every reward inside its group (one prompt, G candidates)
  and combines them into ``w_stop = lambda_cer z_cer + lambda_sim z_sim + lambda_end z_end``
  (Eq. 7 and 12).

Choices the paper leaves open (all documented in docs/training/rl.md, section 3):

* ``z`` is a z-score with a per-reward floor on the standard deviation, so that tiny
  differences (CER 0.00 vs 0.01) are not blown up to +-1 when a group is almost uniform.
* ``C`` (reliable tail alignment) = the best-matching hypothesis prefix has a reading CER
  <= ``body_cer_max`` against the whole reference.
* ``V`` (reliable, no tail insertion) = ``C`` and ``I_tail == 0``.
* ``t_end`` = min(end of the last ASR word, end of the last frame above the energy floor);
  energy only when the ASR has no word timestamps.
* ``[x]`` in Eq. 11 is ``max(0, x)``.
* ``p_nostop`` (not in the paper): 1 when the candidate hit the frame budget without the stop
  head firing. Set ``lambda_nostop: 0`` for the paper-only reward.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np

FRAME_RATE_HZ = 12.5  # VAE latent frames per second (24 kHz / 1920)


@dataclass(frozen=True)
class RewardConfig:
    """Weights and thresholds (see docs/training/rl.md section 3 for the reasons)."""

    # Eq. 7 / 12: w_stop = lambda_cer z_cer + lambda_sim z_sim + lambda_end z_end
    lambda_cer: float = 1.0
    lambda_sim: float = 0.5
    lambda_end: float = 1.0
    # R_end = -(lambda_ins p_ins + lambda_miss p_miss + lambda_over p_over + lambda_nostop p_nostop)
    lambda_ins: float = 1.0
    lambda_miss: float = 1.0
    lambda_over: float = 0.5
    lambda_nostop: float = 0.5  # not in the paper (0 = paper only)
    # R_cer = 1 - min(cer_clip, CER)
    cer_clip: float = 1.0
    # Eq. 9: K (tail window, reading characters) and the "almost exact" threshold of C
    tail_window: int = 8
    body_cer_max: float = 0.1
    # Eq. 11: grace g (seconds). J1 learned to emit 0.48 s of silence before stopping.
    grace_s: float = 0.7
    # t_end estimation from the waveform
    energy_floor_db: float = -40.0  # relative to the loudest 20 ms frame
    energy_abs_floor: float = 1e-4  # absolute RMS floor (digital silence)
    energy_hop_s: float = 0.02
    use_asr_timestamps: bool = True
    # z-score: std floor per reward (avoid amplifying noise), epsilon, clip of w
    std_floor_cer: float = 0.02
    std_floor_sim: float = 0.01
    std_floor_end: float = 0.02
    eps: float = 1e-6
    adv_clip: float = 3.0
    # frame-level stop supervision targets
    stop_pad_s: float = 0.48  # stop this long after t_end (= J1's 6 silence frames)
    miss_tol: int = 1  # a "complete" candidate may lack this many tail characters
    early_stop_min_units: int = 2  # an early stop must have lost at least this many

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> RewardConfig:
        raw = dict(raw or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise KeyError(f"unknown reward option(s) {unknown}; known: {sorted(known)}")
        return cls(**raw)


# --------------------------------------------------------------------------- text


@dataclass(frozen=True)
class UnitScore:
    """Alignment of the reference units with the hypothesis units (one candidate)."""

    n_ref: int
    distance: int  # Levenshtein(ref, hyp)
    i_tail: int  # trailing inserted units after the best-matching hypothesis prefix
    d_tail: int  # trailing reference units missing after the best-matched reference prefix
    body_distance: int  # min_k d(ref, hyp[:k]) (the hypothesis without its extra tail)
    prefix_distance: int  # d(ref[:n_ref - d_tail], hyp) (the reference without its lost tail)

    @property
    def cer(self) -> float:
        return self.distance / self.n_ref if self.n_ref else 0.0


def _prefix_distances(ref: str, hyp: str) -> tuple[list[int], list[int]]:
    """``(d(ref, hyp[:k]) for k in 0..m, d(ref[:i], hyp) for i in 0..n)`` (plain Levenshtein).

    Same definition as ``hojo_jp.eval.cer.prefix_distances`` (kept local so the reward does
    not depend on the evaluation package's internals).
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


def score_units(ref: str, hyp: str) -> UnitScore:
    """Tail insertion / deletion counts as in ``hojo_jp.eval.failures.detect_failures``."""
    n = len(ref)
    hyp_prefix, ref_prefix = _prefix_distances(ref, hyp)
    distance = hyp_prefix[len(hyp)]
    best = min(hyp_prefix)
    i_tail = len(hyp) - hyp_prefix.index(best)  # shortest best prefix -> the rest is extra
    best_r = min(ref_prefix)
    keep = len(ref_prefix) - 1 - ref_prefix[::-1].index(best_r)  # longest best ref prefix
    d_tail = n - keep
    return UnitScore(
        n_ref=n,
        distance=distance,
        i_tail=i_tail,
        d_tail=d_tail,
        body_distance=best,
        prefix_distance=best_r,
    )


# --------------------------------------------------------------------------- audio


def speech_end_seconds(wav: np.ndarray, sr: int, cfg: RewardConfig) -> float:
    """End of the last 20 ms frame whose RMS is above the floor (0.0 for silence)."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    hop = max(1, int(round(cfg.energy_hop_s * sr)))
    n = len(x) // hop
    if n == 0:
        return 0.0
    rms = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-20)
    peak = float(rms.max())
    thr = max(peak * 10.0 ** (cfg.energy_floor_db / 20.0), cfg.energy_abs_floor)
    above = np.flatnonzero(rms > thr)
    if above.size == 0:
        return 0.0
    return float((above[-1] + 1) * hop / sr)


# --------------------------------------------------------------------------- one candidate


@dataclass
class CandidateReward:
    cer: float  # reading CER (may exceed 1)
    r_cer: float
    sim: float
    r_sim: float
    p_ins: float
    p_miss: float
    p_over: float
    p_nostop: float
    r_end: float
    c: int  # C^(k): reliable alignment
    v: int  # V^(k): reliable and no tail insertion
    t_end: float  # estimated end of the content (s)
    duration_s: float
    i_tail: int
    d_tail: int
    n_ref: int
    stopped: bool
    #: frame-level stop supervision: ``"end"`` (stop label at ``stop_frame - 1``, continue
    #: before it), ``"early"`` (continue on every frame, the stop came too early) or ``None``
    stop_mode: str | None = None
    stop_frame: int = 0  # number of supervised frames
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def candidate_reward(
    ref_units: str,
    hyp_units: str,
    *,
    sim: float,
    duration_s: float,
    speech_end_s: float,
    asr_end_s: float | None,
    stopped: bool,
    frames: int,
    cfg: RewardConfig,
) -> CandidateReward:
    """All per-candidate quantities (paper Eq. 5, 6, 9, 11 and the R_end line)."""
    us = score_units(ref_units, hyp_units)
    n_x = max(1, us.n_ref)
    cer = us.cer if us.n_ref else 0.0
    r_cer = 1.0 - min(cfg.cer_clip, cer)

    c = int(us.n_ref > 0 and us.body_distance / n_x <= cfg.body_cer_max)
    v = int(c == 1 and us.i_tail == 0)
    window = max(1, min(cfg.tail_window, n_x))
    p_ins = c * min(1.0, us.i_tail / n_x)
    p_miss = min(us.d_tail, window) / window

    t_end = speech_end_s
    if cfg.use_asr_timestamps and asr_end_s is not None and asr_end_s > 0:
        t_end = min(speech_end_s, asr_end_s) if speech_end_s > 0 else asr_end_s
    t_end = min(t_end, duration_s)
    over = 0.0
    if v and t_end > 0:
        over = min(1.0, max(0.0, duration_s - t_end - cfg.grace_s) / t_end)
    p_over = float(over)
    p_nostop = 0.0 if stopped else 1.0
    r_end = -(
        cfg.lambda_ins * p_ins
        + cfg.lambda_miss * p_miss
        + cfg.lambda_over * p_over
        + cfg.lambda_nostop * p_nostop
    )

    # frame-level stop target
    stop_mode: str | None = None
    stop_frame = 0
    complete = c == 1 and us.i_tail == 0 and us.d_tail <= cfg.miss_tol and t_end > 0
    if complete:
        stop_mode = "end"
        if stopped and p_over == 0.0:
            stop_frame = frames  # its own stop is right: reinforce it
        else:  # ran past the end: stop stop_pad_s after the content
            stop_frame = int(math.ceil((t_end + cfg.stop_pad_s) * FRAME_RATE_HZ))
        stop_frame = max(1, min(frames, stop_frame))
    elif stopped and us.d_tail >= cfg.early_stop_min_units:
        kept = us.n_ref - us.d_tail
        if kept > 0 and us.prefix_distance / kept <= cfg.body_cer_max:
            stop_mode = "early"  # a clean prefix that stopped too soon
            stop_frame = frames

    return CandidateReward(
        cer=float(cer),
        r_cer=float(r_cer),
        sim=float(sim),
        r_sim=float(sim),
        p_ins=float(p_ins),
        p_miss=float(p_miss),
        p_over=p_over,
        p_nostop=p_nostop,
        r_end=float(r_end),
        c=c,
        v=v,
        t_end=float(t_end),
        duration_s=float(duration_s),
        i_tail=us.i_tail,
        d_tail=us.d_tail,
        n_ref=us.n_ref,
        stopped=bool(stopped),
        stop_mode=stop_mode,
        stop_frame=int(stop_frame),
    )


# --------------------------------------------------------------------------- groups


def group_zscore(values: Sequence[float], *, std_floor: float, eps: float = 1e-6) -> np.ndarray:
    """``(r - mean) / max(std, std_floor)`` inside one group (population std).

    A group whose spread is below ``std_floor`` gets proportionally small scores instead of
    +-1 (z-score of noise); a constant group gets zeros.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return x
    std = float(x.std())
    return (x - x.mean()) / max(std, std_floor, eps)


@dataclass
class Advantages:
    w: np.ndarray  # final weight per candidate (Eq. 12, clipped)
    z_cer: np.ndarray
    z_sim: np.ndarray
    z_end: np.ndarray
    zero_var_groups: int  # groups whose w is all zero (no signal)


def group_advantages(
    rewards: Sequence[CandidateReward], group_ids: Sequence[int], cfg: RewardConfig
) -> Advantages:
    """Eq. 7 + 12 with group-wise normalisation; ``group_ids[i]`` = prompt of candidate i."""
    n = len(rewards)
    if n != len(group_ids):
        raise ValueError("rewards and group_ids differ in length")
    gid = np.asarray(group_ids)
    z_cer, z_sim, z_end = np.zeros(n), np.zeros(n), np.zeros(n)
    for g in np.unique(gid):
        idx = np.flatnonzero(gid == g)
        z_cer[idx] = group_zscore(
            [rewards[i].r_cer for i in idx], std_floor=cfg.std_floor_cer, eps=cfg.eps
        )
        z_sim[idx] = group_zscore(
            [rewards[i].r_sim for i in idx], std_floor=cfg.std_floor_sim, eps=cfg.eps
        )
        z_end[idx] = group_zscore(
            [rewards[i].r_end for i in idx], std_floor=cfg.std_floor_end, eps=cfg.eps
        )
    w = cfg.lambda_cer * z_cer + cfg.lambda_sim * z_sim + cfg.lambda_end * z_end
    if cfg.adv_clip > 0:
        w = np.clip(w, -cfg.adv_clip, cfg.adv_clip)
    zero = sum(1 for g in np.unique(gid) if np.allclose(w[gid == g], 0.0))
    return Advantages(w=w, z_cer=z_cer, z_sim=z_sim, z_end=z_end, zero_var_groups=zero)


def stop_labels(reward: CandidateReward) -> np.ndarray | None:
    """Labels (1-D int64, one per supervised frame from frame 0), or ``None``.

    ``"end"``: 0 on frames ``0..stop_frame-2`` and 1 on ``stop_frame-1`` (the frame after which
    the AR loop should stop, as the SFT labels: stop after the trailing silence).
    ``"early"``: 0 on every generated frame (the stop head fired too soon).
    """
    if reward.stop_mode is None or reward.stop_frame <= 0:
        return None
    labels = np.zeros(reward.stop_frame, dtype=np.int64)
    if reward.stop_mode == "end":
        labels[-1] = 1
    return labels


__all__ = [
    "FRAME_RATE_HZ",
    "Advantages",
    "CandidateReward",
    "RewardConfig",
    "UnitScore",
    "candidate_reward",
    "group_advantages",
    "group_zscore",
    "score_units",
    "speech_end_seconds",
    "stop_labels",
]
