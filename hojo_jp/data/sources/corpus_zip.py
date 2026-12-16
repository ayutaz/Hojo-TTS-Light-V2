"""JVS / JSUT from their official distribution zips (already downloaded; this module
never downloads anything).

* JVS (``jvs_ver1.zip``): ``jvs_ver1/jvsNNN/<subset>/wav24kHz16bit/<ID>.wav`` with
  ``jvs_ver1/jvsNNN/<subset>/transcripts_utf8.txt`` (``ID:text``) and
  ``jvs_ver1/gender_f0range.txt`` (``speaker Male_or_Female minf0 maxf0``).
  One shard per speaker (``jvs001`` ...).
* JSUT (``jsut_ver1.1.zip``): ``jsut_ver1.1/<subset>/wav/<ID>.wav`` with
  ``jsut_ver1.1/<subset>/transcript_utf8.txt``. One shard per subset.

The archive may also be a remote file: pass any seekable binary file object (for
example :class:`hojo_jp.data.sources.http.RangeFile`) instead of a path.
"""

from __future__ import annotations

import functools
import re
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import IO

from hojo_jp.data.sources.accounting import AccountingOptions, ShardReport
from hojo_jp.data.sources.base import RawUtterance
from hojo_jp.data.sources.moe import PlanEntry, _iter_shards, iter_plan, wav_seconds_from_size

ZipInput = str | Path | IO[bytes]

JVS_SUBSETS: tuple[str, ...] = ("parallel100", "nonpara30", "whisper10", "falset10")
JVS_DEFAULT_SUBSETS: tuple[str, ...] = ("parallel100", "nonpara30")
JSUT_SUBSETS: tuple[str, ...] = (
    "basic5000",
    "countersuffix26",
    "loanword128",
    "onomatopee300",
    "precedent130",
    "repeat500",
    "travel1000",
    "utparaphrase512",
    "voiceactress100",
)

_JVS_WAV = re.compile(r"(?:^|/)(jvs\d{3})/([^/]+)/wav24kHz16bit/([^/]+)\.wav$")
_JVS_TRANSCRIPT = re.compile(r"(?:^|/)(jvs\d{3})/([^/]+)/transcripts_utf8\.txt$")
_JSUT_WAV = re.compile(r"(?:^|/)([^/]+)/wav/([^/]+)\.wav$")
_JSUT_TRANSCRIPT = re.compile(r"(?:^|/)([^/]+)/transcript_utf8\.txt$")


def parse_colon_transcript(text: str) -> dict[str, str]:
    """``ID:text`` lines (JVS / JSUT) -> ``{ID: text}``."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip().lstrip("﻿")
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        out[key.strip()] = value.strip()
    return out


def parse_jvs_gender(text: str) -> dict[str, str]:
    """``gender_f0range.txt`` -> ``{"jvs001": "M", ...}``."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        cols = line.split()
        if len(cols) >= 2 and cols[0].startswith("jvs") and cols[1] in ("M", "F"):
            out[cols[0]] = cols[1]
    return out


def _open(archive: ZipInput) -> zipfile.ZipFile:
    return zipfile.ZipFile(archive if not isinstance(archive, Path) else str(archive))


class JvsSource:
    """JVS corpus (100 speakers, 24 kHz, manual transcripts).

    Args:
        archive: Path to ``jvs_ver1.zip`` (or a seekable file object).
        subsets: Which of :data:`JVS_SUBSETS` to read (default parallel100 + nonpara30).
        speakers: Restrict to these speakers (``jvs001`` ...).
        accounting: Reconciliation options. JVS has a few known missing WAVs, so the
            default missing threshold is 5 % per speaker.
    """

    name = "jvs"

    def __init__(
        self,
        archive: ZipInput,
        *,
        subsets: Sequence[str] = JVS_DEFAULT_SUBSETS,
        speakers: Sequence[str] | None = None,
        accounting: AccountingOptions | None = None,
    ) -> None:
        unknown = set(subsets) - set(JVS_SUBSETS)
        if unknown:
            raise ValueError(f"unknown JVS subsets: {sorted(unknown)}")
        self.archive = archive
        self.subsets = tuple(subsets)
        self.speakers = list(speakers) if speakers is not None else None
        self.accounting = AccountingOptions.of(accounting, max_missing_ratio=0.05)
        self.reports: dict[str, ShardReport] = {}
        self._zf: zipfile.ZipFile | None = None

    def _zip(self) -> zipfile.ZipFile:
        if self._zf is None:
            self._zf = _open(self.archive)
        return self._zf

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def list_shards(self) -> list[str]:
        if self.speakers is not None:
            return list(self.speakers)
        found = {m.group(1) for n in self._zip().namelist() if (m := _JVS_WAV.search(n))}
        return sorted(found)

    def _genders(self) -> dict[str, str]:
        zf = self._zip()
        for name in zf.namelist():
            if name.endswith("gender_f0range.txt"):
                return parse_jvs_gender(zf.read(name).decode("utf-8", errors="replace"))
        return {}

    def _plan(self, speaker: str) -> Iterator[PlanEntry]:
        zf = self._zip()
        gender = self._genders().get(speaker)
        wavs: dict[str, dict[str, zipfile.ZipInfo]] = {s: {} for s in self.subsets}
        transcripts: dict[str, dict[str, str]] = {}
        for info in zf.infolist():
            if (m := _JVS_WAV.search(info.filename)) and m.group(1) == speaker:
                if m.group(2) in wavs:
                    wavs[m.group(2)][m.group(3)] = info
            elif (t := _JVS_TRANSCRIPT.search(info.filename)) and t.group(1) == speaker:
                if t.group(2) in wavs:
                    text = zf.read(info).decode("utf-8", errors="replace")
                    transcripts[t.group(2)] = parse_colon_transcript(text)
        for subset in self.subsets:
            lines = transcripts.get(subset, {})
            for wav_id in sorted(set(wavs[subset]) | set(lines)):
                member = wavs[subset].get(wav_id)
                key = f"{speaker}/{subset}/{wav_id}"
                if member is None:
                    yield PlanEntry(key=key, expected_seconds=0.0, missing_reason="wav_missing")
                    continue
                seconds = wav_seconds_from_size(member.file_size, 24_000 * 2)
                if wav_id not in lines:
                    yield PlanEntry(
                        key=key, expected_seconds=seconds, missing_reason="no_transcript"
                    )
                    continue
                yield PlanEntry(
                    key=key,
                    expected_seconds=seconds,
                    utt_id=f"jvs:{speaker}:{subset}:{wav_id}",
                    speaker_key=f"jvs/{speaker}",
                    text=lines[wav_id],
                    text_source="manual",
                    read=functools.partial(zf.read, member),
                    meta={"subset": subset, "gender": gender, "file": member.filename},
                )

    def _run(self, shard: str, start: int, limit: int | None) -> Iterator[RawUtterance]:
        return iter_plan(
            source=self.name,
            shard=shard,
            plan=self._plan(shard),
            start=start,
            limit=limit,
            accounting=self.accounting,
            reports=self.reports,
        )

    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None, start: int = 0
    ) -> Iterator[RawUtterance]:
        shards = [shard] if shard is not None else self.list_shards()
        return _iter_shards(shards, self._run, start=start, limit=limit)


class JsutSource:
    """JSUT corpus (1 female speaker, 48 kHz, manual transcripts). Shard = subset."""

    name = "jsut"

    def __init__(
        self,
        archive: ZipInput,
        *,
        subsets: Sequence[str] | None = None,
        accounting: AccountingOptions | None = None,
    ) -> None:
        self.archive = archive
        self.subsets = list(subsets) if subsets is not None else None
        self.accounting = AccountingOptions.of(accounting)
        self.reports: dict[str, ShardReport] = {}
        self._zf: zipfile.ZipFile | None = None

    def _zip(self) -> zipfile.ZipFile:
        if self._zf is None:
            self._zf = _open(self.archive)
        return self._zf

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def list_shards(self) -> list[str]:
        if self.subsets is not None:
            return list(self.subsets)
        found = {m.group(1) for n in self._zip().namelist() if (m := _JSUT_WAV.search(n))}
        return sorted(found)

    def _plan(self, subset: str) -> Iterator[PlanEntry]:
        zf = self._zip()
        wavs: dict[str, zipfile.ZipInfo] = {}
        lines: dict[str, str] = {}
        for info in zf.infolist():
            if (m := _JSUT_WAV.search(info.filename)) and m.group(1) == subset:
                wavs[m.group(2)] = info
            elif (t := _JSUT_TRANSCRIPT.search(info.filename)) and t.group(1) == subset:
                lines = parse_colon_transcript(zf.read(info).decode("utf-8", errors="replace"))
        for wav_id in sorted(set(wavs) | set(lines)):
            member = wavs.get(wav_id)
            key = f"{subset}/{wav_id}"
            if member is None:
                yield PlanEntry(key=key, expected_seconds=0.0, missing_reason="wav_missing")
                continue
            seconds = wav_seconds_from_size(member.file_size, 48_000 * 2)
            if wav_id not in lines:
                yield PlanEntry(key=key, expected_seconds=seconds, missing_reason="no_transcript")
                continue
            yield PlanEntry(
                key=key,
                expected_seconds=seconds,
                utt_id=f"jsut:{subset}:{wav_id}",
                speaker_key="jsut/jsut",
                text=lines[wav_id],
                text_source="manual",
                read=functools.partial(zf.read, member),
                meta={"subset": subset, "gender": "F", "file": member.filename},
            )

    def _run(self, shard: str, start: int, limit: int | None) -> Iterator[RawUtterance]:
        return iter_plan(
            source=self.name,
            shard=shard,
            plan=self._plan(shard),
            start=start,
            limit=limit,
            accounting=self.accounting,
            reports=self.reports,
        )

    def iter_utterances(
        self, *, shard: str | None = None, limit: int | None = None, start: int = 0
    ) -> Iterator[RawUtterance]:
        shards = [shard] if shard is not None else self.list_shards()
        return _iter_shards(shards, self._run, start=start, limit=limit)
