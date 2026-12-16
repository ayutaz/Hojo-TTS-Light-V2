"""Run the stages over a source shard by shard, write outputs, measure throughput."""

from __future__ import annotations

import importlib
import subprocess
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

from loguru import logger

from hojo_jp.data.pipeline.config import STAGE_ORDER, PipelineConfig
from hojo_jp.data.pipeline.types import Item, Stage
from hojo_jp.data.pipeline.writer import DatasetWriter

__all__ = [
    "STAGE_FACTORIES",
    "build_stages",
    "code_version",
    "run",
    "summarize",
]

#: stage name -> (module, stage class, config class). Imported lazily so that a run
#: without ASR never imports transformers, and so on.
STAGE_FACTORIES: dict[str, tuple[str, str, str]] = {
    "resample": ("hojo_jp.data.pipeline.audio", "ResampleStage", "ResampleConfig"),
    "trim": ("hojo_jp.data.pipeline.audio", "TrimStage", "TrimConfig"),
    "loudness": ("hojo_jp.data.pipeline.audio", "LoudnessStage", "LoudnessConfig"),
    "length": ("hojo_jp.data.pipeline.audio", "LengthStage", "LengthConfig"),
    "text": ("hojo_jp.data.pipeline.text", "TextStage", "TextConfig"),
    "quality": ("hojo_jp.data.pipeline.quality", "QualityStage", "QualityConfig"),
    "asr": ("hojo_jp.data.pipeline.asr", "AsrStage", "AsrConfig"),
    "features": ("hojo_jp.data.pipeline.features", "FeatureStage", "FeaturesConfig"),
}


def build_stages(cfg: PipelineConfig, overrides: Mapping[str, Stage] | None = None) -> list[Stage]:
    """Instantiate the enabled stages in :data:`STAGE_ORDER` (``overrides`` replace by name)."""
    overrides = dict(overrides or {})
    stages: list[Stage] = []
    for name in STAGE_ORDER:
        if name in overrides:
            stages.append(overrides[name])
            continue
        if not cfg.stage_enabled(name):
            continue
        module, stage_cls, config_cls = STAGE_FACTORIES[name]
        mod = importlib.import_module(module)
        config = getattr(mod, config_cls).from_mapping(cfg.stage_section(name))
        stages.append(getattr(mod, stage_cls)(config))
    return stages


def code_version(repo: str | Path = ".") -> dict[str, Any]:
    """Git commit of the code and whether the working tree differs from it."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "hojo_jp", "model", "configs"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def _chunks(it: Iterable[Any], size: int) -> Iterator[list[Any]]:
    iterator = iter(it)
    while chunk := list(islice(iterator, size)):
        yield chunk


#: Keys of ``stage.timings`` that are amounts, not seconds (left out of time reports).
_NON_TIME_KEYS = frozenset({"audio_seconds"})


def _stage_detail(stages: Sequence[Stage]) -> dict[str, float]:
    """Cumulative sub-timings ``"<stage>.<key>"`` of the stages that keep ``timings``."""
    out: dict[str, float] = {}
    for stage in stages:
        timings = getattr(stage, "timings", None)
        if not isinstance(timings, Mapping):
            continue
        for key, value in timings.items():
            if key in _NON_TIME_KEYS or key == stage.name or not isinstance(value, (int, float)):
                continue
            out[f"{stage.name}.{key}"] = float(value)
    return out


def _detail_delta(after: Mapping[str, float], before: Mapping[str, float]) -> dict[str, float]:
    return {k: v - before.get(k, 0.0) for k, v in after.items() if v - before.get(k, 0.0) > 0.0}


def _fmt_seconds(timings: Mapping[str, float], hours: float) -> str:
    parts = []
    for name, sec in timings.items():
        rate = f" ({sec / hours:.0f} s/h)" if hours > 0 else ""
        parts.append(f"{name} {sec:.1f}s{rate}")
    return ", ".join(parts)


class _Progress:
    """Logs throughput and per-stage seconds every ``every`` items of a shard."""

    def __init__(
        self,
        every: int,
        shard_id: int,
        items: Sequence[Item],
        stages: Sequence[Stage],
        t0: float,
    ) -> None:
        self.every = max(0, int(every))
        self.shard_id = shard_id
        self.n = len(items)
        self.stages = stages
        self.t0 = t0
        self.detail0 = _stage_detail(stages)
        self.logged = 0

    def update(self, done: int, items: Sequence[Item], timings: Mapping[str, float]) -> None:
        if self.every <= 0 or done >= self.n or done // self.every <= self.logged // self.every:
            return
        self.logged = done
        hours = sum(it.orig_duration for it in items[:done]) / 3600.0
        wall = time.perf_counter() - self.t0
        rate = f"{wall / hours:.0f} s/h" if hours > 0 else "- s/h"
        detail = _detail_delta(_stage_detail(self.stages), self.detail0)
        logger.info(
            "progress shard {}: {}/{} items, {:.3f} h in {:.1f} s ({}); stages: {}; detail: {}",
            self.shard_id,
            done,
            self.n,
            hours,
            wall,
            rate,
            _fmt_seconds(timings, hours),
            _fmt_seconds(detail, hours),
        )


def _process_items(
    items: Sequence[Item],
    stages: Sequence[Stage],
    batch_size: int,
    timings: dict[str, float],
    progress: _Progress | None = None,
) -> None:
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        for stage in stages:
            alive = [it for it in batch if not it.rejected]
            if not alive:
                break
            t0 = time.perf_counter()
            stage.process(alive)
            timings[stage.name] = timings.get(stage.name, 0.0) + time.perf_counter() - t0
        for it in batch:
            it.release_audio()
        if progress is not None:
            progress.update(min(start + batch_size, len(items)), items, timings)


def summarize(
    shard_stats: Sequence[Mapping[str, Any]], stage_names: Sequence[str]
) -> dict[str, Any]:
    """Acceptance rates (overall and per stage) and throughput per hour of input audio."""
    n_in = sum(int(s["n_input"]) for s in shard_stats)
    n_acc = sum(int(s["n_accepted"]) for s in shard_stats)
    in_sec = sum(float(s["input_sec"]) for s in shard_stats)
    acc_sec = sum(float(s["accepted_sec"]) for s in shard_stats)
    wall = sum(float(s["wall_sec"]) for s in shard_stats)
    stage_sec: dict[str, float] = {}
    detail_sec: dict[str, float] = {}
    rejected: dict[str, dict[str, int]] = {}
    rejected_sec: dict[str, float] = {}
    for s in shard_stats:
        for k, v in s.get("stage_seconds", {}).items():
            stage_sec[k] = stage_sec.get(k, 0.0) + float(v)
        for k, v in s.get("stage_detail_seconds", {}).items():
            detail_sec[k] = detail_sec.get(k, 0.0) + float(v)
        for stage, reasons in s.get("rejected", {}).items():
            bucket = rejected.setdefault(stage, {})
            for reason, n in reasons.items():
                bucket[reason] = bucket.get(reason, 0) + int(n)
        for stage, sec in s.get("rejected_sec", {}).items():
            rejected_sec[stage] = rejected_sec.get(stage, 0.0) + float(sec)
    hours = in_sec / 3600.0
    per_stage = []
    reaching = n_in
    ordered = list(stage_names) + sorted(set(rejected) - set(stage_names))
    for name in ordered:
        n_rej = sum(rejected.get(name, {}).values())
        per_stage.append(
            {
                "stage": name,
                "reached": reaching,
                "rejected": n_rej,
                "pass_rate": None if reaching == 0 else (reaching - n_rej) / reaching,
                "rejected_hours": rejected_sec.get(name, 0.0) / 3600.0,
                "reasons": rejected.get(name, {}),
                "seconds": stage_sec.get(name, 0.0),
                "sec_per_input_hour": None if hours == 0 else stage_sec.get(name, 0.0) / hours,
            }
        )
        reaching -= n_rej
    return {
        "shards": len(shard_stats),
        "n_input": n_in,
        "n_accepted": n_acc,
        "acceptance_rate": None if n_in == 0 else n_acc / n_in,
        "input_hours": hours,
        "accepted_hours": acc_sec / 3600.0,
        "accepted_hours_rate": None if in_sec == 0 else acc_sec / in_sec,
        "wall_sec": wall,
        "wall_sec_per_input_hour": None if hours == 0 else wall / hours,
        "real_time_factor": None if in_sec == 0 else wall / in_sec,
        "source_sec": stage_sec.get("source", 0.0),
        "write_sec": stage_sec.get("write", 0.0),
        "stages": per_stage,
        "stage_detail_seconds": detail_sec,
    }


def run(
    cfg: PipelineConfig,
    *,
    source: Iterable[Any],
    stages: Sequence[Stage],
    raw_config: Mapping[str, Any],
    config_sha256: str,
    code: Mapping[str, Any],
    num_workers: int = 1,
    worker_index: int = 0,
    on_shard: Callable[[dict[str, Any]], None] | None = None,
    progress_every: int | None = None,
    shard_id_base: int = 0,
    max_shards: int | None = None,
    close_stages: bool = True,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Process ``source`` in shards of ``cfg.shard_size`` inputs.

    Shards with a done marker are skipped (resume). With ``num_workers > 1`` this process
    only handles shards whose id satisfies ``id % num_workers == worker_index``; every
    worker iterates the same deterministic source. ``limit_hours`` stops after the shard
    in which the processed input reaches that many hours; with several workers it is the
    total, so each worker stops at ``limit_hours / num_workers`` of its own shards. Every ``progress_every`` inputs
    (default ``runtime.progress_every`` or 500; 0 = off) a progress line with the seconds
    per stage and per stage phase (``stage.timings``) is logged.

    Appending to an existing ``output_dir`` (e.g. one game at a time): shard ids start at
    ``shard_id_base`` and a source that would need more than ``max_shards`` shards fails
    before writing into the next range. ``close_stages=False`` keeps the stages (and their
    models) open for the next call; ``write_manifest=False`` skips ``manifest.json``
    (write it once at the end; concurrent writers would race on it).
    """
    if shard_id_base < 0:
        raise ValueError("shard_id_base must be >= 0")
    if progress_every is None:
        progress_every = int(cfg.runtime.get("progress_every", 500) or 0)
    provenance: dict[str, Any] = {}
    for stage in stages:
        prov = getattr(stage, "provenance", None)
        if prov:
            provenance[stage.name] = dict(prov)
    feat = provenance.get("features", {})
    version = cfg.preprocessing_version
    writer = DatasetWriter(
        cfg.output_dir,
        latent_meta={
            "vae_checkpoint_sha256": feat.get("vae_sha256", "none"),
            "preprocessing_version": version,
        },
        speaker_meta={
            "speaker_encoder_sha256": feat.get("speaker_encoder_sha256", "none"),
            "preprocessing_version": version,
        },
        latent_dtype=str(cfg.writer.get("latent_dtype", "float16")),
        speaker_dtype=str(cfg.writer.get("speaker_dtype", "float16")),
        id_style=str(cfg.writer.get("id_style", "source")),
    )
    processed_sec = 0.0
    shard_id = shard_id_base
    source_iter = iter(source)
    while True:
        t_src = time.perf_counter()
        raws = list(islice(source_iter, cfg.shard_size))
        src_sec = time.perf_counter() - t_src
        if not raws:
            break
        if max_shards is not None and shard_id - shard_id_base >= max_shards:
            raise RuntimeError(
                f"source needs more than max_shards={max_shards} shards "
                f"(ids {shard_id_base}..{shard_id_base + max_shards - 1})"
            )
        mine = shard_id % num_workers == worker_index
        if not mine or writer.is_done(shard_id):
            if mine:
                logger.info("shard {} already done, skipping", shard_id)
            shard_id += 1
            continue
        t0 = time.perf_counter()
        timings: dict[str, float] = {"source": src_sec}
        items: list[Item] = []
        for raw in raws:
            try:
                items.append(Item.from_raw(raw))
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "invalid input {}:{}: {}",
                    getattr(raw, "source", "?"),
                    getattr(raw, "utt_id", "?"),
                    exc,
                )
        progress = _Progress(progress_every, shard_id, items, stages, t0 - src_sec)
        _process_items(items, stages, cfg.batch_size, timings, progress)
        detail = _detail_delta(_stage_detail(stages), progress.detail0)
        wall = time.perf_counter() - t0 + src_sec
        stats = writer.write_shard(
            shard_id,
            items,
            timings=timings,
            wall_sec=wall,
            extra_stats={
                "invalid_inputs": len(raws) - len(items),
                "stage_detail_seconds": detail,
            },
        )
        processed_sec += stats["input_sec"]
        hours = stats["input_sec"] / 3600
        logger.info(
            "shard {}: {}/{} accepted, {:.2f} h in {:.1f} s ({}); stages: {}; detail: {}",
            shard_id,
            stats["n_accepted"],
            stats["n_input"],
            hours,
            stats["wall_sec"],
            f"{stats['wall_sec'] / hours:.0f} s/h" if hours > 0 else "- s/h",
            _fmt_seconds(stats["stage_seconds"], hours),
            _fmt_seconds(detail, hours),
        )
        if on_shard is not None:
            on_shard(stats)
        shard_id += 1
        if cfg.limit_hours is not None and processed_sec >= cfg.limit_hours * 3600 / max(
            1, num_workers
        ):
            logger.info("limit_hours={} reached", cfg.limit_hours)
            break
    if close_stages:
        for stage in stages:
            close = getattr(stage, "close", None)
            if callable(close):
                close()
    if write_manifest:
        writer.write_manifest(
            config=raw_config, config_sha256=config_sha256, code=code, provenance=provenance
        )
    summary = summarize(writer.shard_stats(), [s.name for s in stages])
    summary["timing_note"] = (
        "stage seconds are wall time of each stage call in this process; "
        "source = reading/decoding inputs, write = writing the shard"
    )
    return summary
