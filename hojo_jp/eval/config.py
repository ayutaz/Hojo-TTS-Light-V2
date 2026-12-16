"""Evaluation run configuration (YAML).

Minimal example (see configs/eval/ for complete ones)::

    experiment_id: hojo-ja-step30k
    eval_set: eval_sets/hojo_ja_cat_v1/eval_set.json
    mode: audio_dir            # audio_dir | synth | real
    audio_dir: runs/synth/hojo-ja-step30k
    system: {name: hojo-ja, checkpoint: ckpt/step30k, frontend: none}
    asr:
      primary: {backend: hf_whisper, model: kotoba-whisper-v2.0, max_new_tokens: 128}
    metrics: {reading_converter: pyopenjtalk_cutetts}

``system.frontend`` is mandatory: the CuteTTS-jp numbers differ by 17pt between input
frontends (30.94% base without frontend vs. 13.38%), so a report without it is not comparable.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODES = ("audio_dir", "synth", "real")


@dataclass
class EvalConfig:
    experiment_id: str
    eval_set: str
    system: dict[str, Any]
    asr: dict[str, Any]
    mode: str = "audio_dir"
    eval_set_sha256: str | None = None
    audio_dir: str | None = None
    #: ``{id}``, ``{subset}``, ``{category}`` are available.
    audio_pattern: str = "{id}.wav"
    #: Base directory for relative ``target_audio`` / ``reference_audio`` paths.
    data_root: str | None = None
    output_dir: str = "runs/eval/{experiment_id}"
    limit: int | None = None
    subsets: list[str] | None = None
    categories: list[str] | None = None
    synth: dict[str, Any] | None = None
    #: reading_converter, kana_reference_converter, speaker, f0, mos, failures, max_duration_s
    metrics: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    notes: str = ""

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if not isinstance(self.system, dict) or "frontend" not in self.system:
            raise ValueError(
                "system.frontend is required (input text frontend: none / accent / kana / ...); "
                "CER is not comparable across frontends"
            )
        if "primary" not in (self.asr or {}):
            raise ValueError("asr.primary is required")
        if self.mode == "audio_dir" and not self.audio_dir:
            raise ValueError("mode=audio_dir needs audio_dir")
        if self.mode == "synth" and not (self.synth and self.synth.get("spec")):
            raise ValueError("mode=synth needs synth.spec")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EvalConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def resolve(self, path: str | None) -> Path | None:
        """Resolve a data path against ``data_root`` (absolute paths pass through)."""
        if path is None:
            return None
        p = Path(path)
        if p.is_absolute() or self.data_root is None:
            return p
        return Path(self.data_root) / p


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> EvalConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    raw.update(overrides or {})
    return EvalConfig.from_dict(raw)
