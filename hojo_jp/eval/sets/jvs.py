"""Unseen-speaker reference clips from a locally extracted JVS corpus (ver1).

JVS audio may not be redistributed, so this module only *describes* a selection: the
resulting :class:`~hojo_jp.eval.manifest.ReferenceSet` holds paths relative to the JVS root,
the SHA-256 of each file's bytes and the transcript. Anyone with their own copy of JVS
can rebuild the identical manifest (same ``content_sha256``).

Expected layout (``jvs_root`` = the extracted ``jvs_ver1/``; its parent also works)::

    jvs_ver1/gender_f0range.txt                       # "jvs001 M 70 250" (+ optional header)
    jvs_ver1/jvs001/parallel100/transcripts_utf8.txt  # "VOICEACTRESS100_001:テキスト"
    jvs_ver1/jvs001/parallel100/wav24kHz16bit/VOICEACTRESS100_001.wav

Selection rule (deterministic, independent of Python's ``random`` and of file-system
order):

1. Candidates per gender are the speakers listed in ``gender_f0range.txt``. They are
   ranked by ``sha256(f"{seed}:{speaker}")`` (hex, ascending).
2. For each speaker, every ``parallel100`` utterance that has both a wav and a transcript
   line is measured (``frames / samplerate`` from the file header) and put in a bucket:
   ``short`` = d < 3.0 s, ``mid`` = 3.0 s <= d <= 6.0 s, ``long`` = d > 6.0 s (both
   boundaries belong to ``mid``).
3. A speaker is *eligible* only if every bucket holds at least ``clips_per_bucket``
   utterances. Ineligible speakers are skipped (recorded in ``meta["skipped_speakers"]``)
   and the next speaker in rank order is taken, so the set always has
   ``speakers_per_gender`` speakers per gender and ``clips_per_bucket`` clips per bucket.
4. Inside a bucket, utterances are ranked by ``sha256(f"{seed}:{speaker}:{utterance}")``
   and the first ``clips_per_bucket`` are taken.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from hojo_jp.eval.manifest import DURATION_BUCKETS, ReferenceClip, ReferenceSet

REFERENCE_SET_NAME = "jvs_unseen_v1"
REFERENCE_SET_VERSION = "1"
JVS_SOURCE = "jvs_ver1"
DEFAULT_SEED = 20261216
SUBSET = "parallel100"
WAV_DIR = "wav24kHz16bit"
TRANSCRIPT_FILE = "transcripts_utf8.txt"
GENDER_FILE = "gender_f0range.txt"

#: Bucket bounds in seconds. short: [0, 3.0), mid: [3.0, 6.0] (closed), long: (6.0, inf).
SHORT_MAX_S = 3.0
LONG_MIN_S = 6.0

LICENSE = (
    "JVS corpus (Takamichi et al., 2019): 音声の再配布不可（学術・非商用研究・個人利用のみ。"
    "商用は配布元に問い合わせ）。このマニフェストは JVS の音声を含まず、jvs_ver1/ からの"
    "相対パス・音声ファイルの SHA-256・発話テキストのみを持つ。音声は各自が公式配布元から取得する。"
    "テキスト（parallel100 = 声優統計コーパスの VOICEACTRESS100 文）は JSUT/JVS 配布物の"
    "LICENCE に従う（JSUT のテキストは CC-BY-SA 4.0 等）。タグ（性別・F0 範囲）は CC BY-SA 4.0。"
)

_SPEAKER_RE = re.compile(r"^jvs\d{3}$")
_GENDER_ALIASES = {"m": "M", "male": "M", "f": "F", "female": "F"}


@dataclass(frozen=True)
class JvsSpeaker:
    speaker: str
    gender: str
    f0_min_hz: float | None = None
    f0_max_hz: float | None = None


@dataclass(frozen=True)
class JvsUtterance:
    speaker: str
    utterance_id: str
    rel_path: str
    text: str
    duration_s: float
    sample_rate: int

    @property
    def bucket(self) -> str:
        return duration_bucket(self.duration_s)


def duration_bucket(duration_s: float) -> str:
    """short (< 3.0 s) / mid (3.0 s .. 6.0 s inclusive) / long (> 6.0 s)."""
    if duration_s < SHORT_MAX_S:
        return "short"
    if duration_s <= LONG_MIN_S:
        return "mid"
    return "long"


def speaker_rank_key(seed: int, speaker: str) -> str:
    return hashlib.sha256(f"{seed}:{speaker}".encode()).hexdigest()


def utterance_rank_key(seed: int, speaker: str, utterance_id: str) -> str:
    return hashlib.sha256(f"{seed}:{speaker}:{utterance_id}".encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_lines(path: Path) -> list[str]:
    # utf-8-sig strips a BOM; splitlines() handles CRLF.
    return path.read_text(encoding="utf-8-sig").splitlines()


def read_gender_f0range(path: str | Path) -> dict[str, JvsSpeaker]:
    """Parse ``gender_f0range.txt``. Lines not starting with ``jvsNNN`` (header) are skipped."""
    out: dict[str, JvsSpeaker] = {}
    for line in _read_lines(Path(path)):
        parts = line.strip().split()
        if not parts or not _SPEAKER_RE.match(parts[0]):
            continue
        if len(parts) < 2:
            raise ValueError(f"{path}: no gender for {parts[0]!r}")
        gender = _GENDER_ALIASES.get(parts[1].lower())
        if gender is None:
            raise ValueError(f"{path}: unknown gender {parts[1]!r} for {parts[0]}")
        f0: list[float | None] = [None, None]
        for i, tok in enumerate(parts[2:4]):
            try:
                f0[i] = float(tok)
            except ValueError:
                f0[i] = None
        out[parts[0]] = JvsSpeaker(parts[0], gender, f0[0], f0[1])
    if not out:
        raise ValueError(f"{path}: no speaker lines found")
    return out


def read_transcripts(path: str | Path) -> dict[str, str]:
    """Parse ``transcripts_utf8.txt`` (``ID:text``; split on the first colon only)."""
    out: dict[str, str] = {}
    for line in _read_lines(Path(path)):
        line = line.strip()
        if not line:
            continue
        utt, sep, text = line.partition(":")
        if not sep:
            raise ValueError(f"{path}: malformed line {line!r}")
        out[utt.strip()] = text.strip()
    return out


def find_jvs_root(path: str | Path) -> Path:
    """Return the directory holding ``gender_f0range.txt`` (``path`` itself or a child)."""
    p = Path(path)
    if (p / GENDER_FILE).is_file():
        return p
    if p.is_dir():
        preferred = p / "jvs_ver1"
        if (preferred / GENDER_FILE).is_file():
            return preferred
        for child in sorted(c for c in p.iterdir() if c.is_dir()):
            if (child / GENDER_FILE).is_file():
                return child
    raise FileNotFoundError(f"JVS root with {GENDER_FILE} not found at or under {p}")


def list_utterances(jvs_root: Path, speaker: str) -> list[JvsUtterance]:
    """parallel100 utterances that have both a wav and a transcript, sorted by id."""
    sub = jvs_root / speaker / SUBSET
    wav_dir = sub / WAV_DIR
    transcript = sub / TRANSCRIPT_FILE
    if not wav_dir.is_dir() or not transcript.is_file():
        return []
    texts = read_transcripts(transcript)
    out: list[JvsUtterance] = []
    for wav in sorted(wav_dir.glob("*.wav")):
        utt = wav.stem
        if utt not in texts:
            continue
        info = sf.info(str(wav))
        out.append(
            JvsUtterance(
                speaker=speaker,
                utterance_id=utt,
                rel_path=wav.relative_to(jvs_root).as_posix(),
                text=texts[utt],
                duration_s=float(info.frames) / float(info.samplerate),
                sample_rate=int(info.samplerate),
            )
        )
    return out


def _pick_per_bucket(
    utts: list[JvsUtterance], *, seed: int, clips_per_bucket: int
) -> tuple[list[JvsUtterance], list[str]]:
    """Return (picked, buckets lacking enough utterances)."""
    picked: list[JvsUtterance] = []
    missing: list[str] = []
    for bucket in DURATION_BUCKETS:
        cands = [u for u in utts if u.bucket == bucket]
        if len(cands) < clips_per_bucket:
            missing.append(bucket)
            continue
        cands.sort(key=lambda u: utterance_rank_key(seed, u.speaker, u.utterance_id))
        picked.extend(cands[:clips_per_bucket])
    return picked, missing


def build_jvs_reference_set(
    jvs_root: str | Path,
    *,
    speakers_per_gender: int = 10,
    seed: int = DEFAULT_SEED,
    clips_per_bucket: int = 1,
    include_text: bool = True,
    exclude_speakers: tuple[str, ...] = (),
) -> ReferenceSet:
    """Build the deterministic JVS unseen-speaker reference set (see module docstring)."""
    if speakers_per_gender < 1 or clips_per_bucket < 1:
        raise ValueError("speakers_per_gender and clips_per_bucket must be >= 1")
    root = find_jvs_root(jvs_root)
    speakers = read_gender_f0range(root / GENDER_FILE)
    excluded = set(exclude_speakers)

    selected: dict[str, list[str]] = {}
    skipped: dict[str, list[str]] = {}
    clips: list[ReferenceClip] = []
    for gender in ("F", "M"):
        pool = sorted(
            (s for s in speakers.values() if s.gender == gender and s.speaker not in excluded),
            key=lambda s: speaker_rank_key(seed, s.speaker),
        )
        chosen: list[str] = []
        for spk in pool:
            if len(chosen) == speakers_per_gender:
                break
            picked, missing = _pick_per_bucket(
                list_utterances(root, spk.speaker), seed=seed, clips_per_bucket=clips_per_bucket
            )
            if missing:
                skipped[spk.speaker] = missing
                continue
            chosen.append(spk.speaker)
            clips.extend(_to_clip(u, spk, root, include_text=include_text) for u in picked)
        if len(chosen) < speakers_per_gender:
            raise ValueError(
                f"only {len(chosen)} eligible {gender} speakers (need {speakers_per_gender}; "
                f"skipped: {sorted(skipped)})"
            )
        selected[gender] = sorted(chosen)

    order = {b: i for i, b in enumerate(DURATION_BUCKETS)}
    clips.sort(key=lambda c: (c.speaker, order[str(c.duration_bucket)], c.id))
    n_spk = 2 * speakers_per_gender
    return ReferenceSet(
        name=REFERENCE_SET_NAME,
        version=REFERENCE_SET_VERSION,
        clips=tuple(clips),
        description=(
            f"JVS ver1 parallel100 からの未学習話者参照音声: 女性 {speakers_per_gender} 名 + "
            f"男性 {speakers_per_gender} 名、話者ごとに short/mid/long を各 {clips_per_bucket} 本"
            f"（計 {n_spk * 3 * clips_per_bucket} 本）。"
        ),
        license=LICENSE,
        meta={
            "seed": seed,
            "speakers_per_gender": speakers_per_gender,
            "clips_per_bucket": clips_per_bucket,
            "subset": SUBSET,
            "selection": (
                "speakers: per gender, ascending sha256(f'{seed}:{speaker}'), skipping speakers "
                "without clips_per_bucket utterances in every bucket; utterances: per bucket, "
                "ascending sha256(f'{seed}:{speaker}:{utterance_id}'); only utterances with "
                "both a wav and a transcript line; duration = frames / samplerate"
            ),
            "duration_buckets_s": {
                "short": [0.0, SHORT_MAX_S],
                "mid": [SHORT_MAX_S, LONG_MIN_S],
                "long": [LONG_MIN_S, None],
            },
            "duration_bucket_rule": "short: d < 3.0; mid: 3.0 <= d <= 6.0; long: d > 6.0",
            "selected_speakers": selected,
            "skipped_speakers": dict(sorted(skipped.items())),
            "excluded_speakers": sorted(excluded),
            "include_text": include_text,
        },
    )


def _to_clip(u: JvsUtterance, spk: JvsSpeaker, root: Path, *, include_text: bool) -> ReferenceClip:
    meta: dict[str, object] = {
        "utterance_id": u.utterance_id,
        "subset": SUBSET,
        "sample_rate": u.sample_rate,
    }
    if spk.f0_min_hz is not None and spk.f0_max_hz is not None:
        meta["f0_range_hz"] = [spk.f0_min_hz, spk.f0_max_hz]
    return ReferenceClip(
        id=f"{u.speaker}-{u.utterance_id}",
        speaker=u.speaker,
        gender=spk.gender,
        source=JVS_SOURCE,
        path=u.rel_path,
        text=u.text if include_text else None,
        duration_s=u.duration_s,
        duration_bucket=u.bucket,
        quality="studio",
        audio_sha256=_sha256_file(root / u.rel_path),
        meta=meta,
    )


def summarize(ref: ReferenceSet) -> Mapping[str, int]:
    """Clip counts per gender and bucket (for the build script's log line)."""
    out: dict[str, int] = {}
    for c in ref.clips:
        key = f"{c.gender}/{c.duration_bucket}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))
