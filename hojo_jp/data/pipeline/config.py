"""Pipeline configuration (YAML or JSON) and its hash."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "PipelineConfig",
    "STAGE_ORDER",
    "config_sha256",
    "load_config",
]

#: Execution order. Cheap filters first, expensive models last; ``length`` runs after
#: trimming, ``text`` needs the final duration (seconds-per-character check).
STAGE_ORDER: tuple[str, ...] = (
    "resample",
    "trim",
    "loudness",
    "length",
    "text",
    "quality",
    "asr",
    "features",
)

#: Top-level keys that do not change the produced data (excluded from the config hash).
_RUNTIME_KEYS = frozenset({"name", "output_dir", "limit_hours", "batch_size", "runtime"})

#: Keys of the ``runtime`` section (process settings; not part of the config hash).
_RUNTIME_SECTION_KEYS = frozenset(
    {"num_threads", "cuda_memory_fraction", "progress_every", "postprocess"}
)

_TOP_KEYS = frozenset(
    {
        "name",
        "output_dir",
        "source",
        "shard_size",
        "batch_size",
        "limit_hours",
        "preprocessing_version",
        "stages",
        "writer",
        "runtime",
    }
)


@dataclass
class PipelineConfig:
    name: str
    output_dir: str
    source: dict[str, Any]
    shard_size: int = 2000
    batch_size: int = 64
    limit_hours: float | None = None
    preprocessing_version: str = "hojo-jp-p1"
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    writer: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> PipelineConfig:
        unknown = sorted(set(data) - _TOP_KEYS)
        if unknown:
            raise ValueError(f"unknown top-level config keys: {unknown}")
        stages = dict(data.get("stages") or {})
        bad = sorted(set(stages) - set(STAGE_ORDER))
        if bad:
            raise ValueError(f"unknown stages {bad}; known: {list(STAGE_ORDER)}")
        for name, section in stages.items():
            if section is None:
                stages[name] = {}
            elif not isinstance(section, Mapping):
                raise ValueError(f"stages.{name} must be a mapping")
            else:
                stages[name] = dict(section)
        cfg = cls(
            name=str(data.get("name", "dataset")),
            output_dir=str(data["output_dir"]),
            source=dict(data.get("source") or {}),
            shard_size=int(data.get("shard_size", 2000)),
            batch_size=int(data.get("batch_size", 64)),
            limit_hours=None if data.get("limit_hours") is None else float(data["limit_hours"]),
            preprocessing_version=str(data.get("preprocessing_version", "hojo-jp-p1")),
            stages=stages,
            writer=dict(data.get("writer") or {}),
            runtime=dict(data.get("runtime") or {}),
        )
        bad_runtime = sorted(set(cfg.runtime) - _RUNTIME_SECTION_KEYS)
        if bad_runtime:
            raise ValueError(
                f"unknown runtime keys {bad_runtime}; known: {sorted(_RUNTIME_SECTION_KEYS)}"
            )
        bad_writer = sorted(set(cfg.writer) - {"latent_dtype", "speaker_dtype", "id_style"})
        if bad_writer:
            raise ValueError(f"unknown writer keys {bad_writer}")
        if cfg.shard_size < 1 or cfg.batch_size < 1:
            raise ValueError("shard_size and batch_size must be positive")
        return cfg

    def stage_enabled(self, name: str) -> bool:
        """A stage runs when it has a section whose ``enabled`` is not false."""
        section = self.stages.get(name)
        return section is not None and bool(section.get("enabled", True))

    def stage_section(self, name: str) -> dict[str, Any]:
        return dict(self.stages.get(name) or {})


def config_sha256(data: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of the config, without runtime-only keys."""
    payload = {k: v for k, v in data.items() if k not in _RUNTIME_KEYS}
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> tuple[PipelineConfig, dict[str, Any]]:
    """Load YAML (``.yaml``/``.yml``) or JSON. Returns the parsed config and the raw mapping."""
    path = Path(path)
    text = path.read_text("utf-8")
    if path.suffix in {".yaml", ".yml"}:
        import yaml  # pyyaml: required by huggingface-hub, so always installed

        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return PipelineConfig.from_mapping(raw), raw
