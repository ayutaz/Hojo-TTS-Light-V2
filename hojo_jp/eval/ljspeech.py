"""Build an :class:`EvalSet` from an LJSpeech-style folder (``metadata.csv`` + ``wavs/``).

For local real-audio checks (ASR floor on a few recordings). The resulting set points at
absolute local paths and is *not* meant to be committed (corpus licences vary).
``metadata.csv`` rows are ``id|text`` or ``id|speaker|text``.
"""

from __future__ import annotations

import re
from pathlib import Path

from .manifest import EvalItem, EvalSet

_DIGIT = re.compile(r"[0-9０-９〇一二三四五六七八九十百千万億]")


def ljspeech_eval_set(
    root: str | Path, *, name: str, limit: int | None = None, version: str = "local"
) -> EvalSet:
    root = Path(root).resolve()
    items: list[EvalItem] = []
    for line in (root / "metadata.csv").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) < 2:
            continue
        uid, speaker, text = (parts[0], None, parts[1]) if len(parts) == 2 else parts[:3]
        wav = root / "wavs" / f"{uid}.wav"
        if not wav.exists():
            continue
        items.append(
            EvalItem(
                id=uid,
                text=text,
                category="number" if _DIGIT.search(text) else "normal",
                speaker=speaker,
                source=f"ljspeech:{root.name}",
                target_audio=str(wav),
            )
        )
        if limit is not None and len(items) >= limit:
            break
    return EvalSet(name=name, version=version, items=tuple(items), license="local only")
