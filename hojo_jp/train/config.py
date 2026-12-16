"""Training configuration (YAML -> dataclasses, strict: unknown keys are errors)."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cattrs
import yaml


def _check_choice(section: str, name: str, value: object, choices: Sequence[object]) -> None:
    if value not in choices:
        raise ValueError(f"{section}.{name} must be one of {list(choices)}, got {value!r}")


@dataclass
class TargetSpec:
    """``target`` is ``"package.module:attribute"``; it is called with ``**kwargs``."""

    target: str
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if ":" not in self.target:
            raise ValueError(f"target must look like 'pkg.module:attr', got {self.target!r}")


@dataclass
class RunConfig:
    output_dir: str = "outputs/train/run"
    seed: int = 1234
    max_steps: int = 1000
    log_every: int = 10

    def __post_init__(self) -> None:
        if self.max_steps < 0 or self.log_every < 1:
            raise ValueError("run.max_steps must be >= 0 and run.log_every >= 1")


@dataclass
class DataConfig:
    """``target`` returns a ``torch.utils.data.Dataset`` or a :class:`hojo_jp.train.data.TrainData`."""

    target: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    batch_size: int = 8
    shuffle: bool = True
    drop_last: bool = True
    num_workers: int = 0
    pin_memory: bool | None = None  # None: only on CUDA

    def __post_init__(self) -> None:
        TargetSpec(self.target)
        if self.batch_size < 1:
            raise ValueError("data.batch_size must be >= 1")


@dataclass
class OptimConfig:
    """AdamW. Defaults follow the Hojo-TTS-Light V2 paper (Sec. 3.2)."""

    lr: float = 5e-5
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.01
    grad_clip: float = 1.0  # <= 0 disables clipping (norm is still logged)
    grad_accum_steps: int = 1
    fused: bool | None = None  # None: fused only on CUDA

    def __post_init__(self) -> None:
        self.betas = (float(self.betas[0]), float(self.betas[1]))
        if self.grad_accum_steps < 1:
            raise ValueError("optim.grad_accum_steps must be >= 1")


@dataclass
class SchedulerConfig:
    name: str = "cosine"
    warmup_ratio: float = 0.01  # used when warmup_steps is None
    warmup_steps: int | None = None
    min_lr_ratio: float = 0.1  # final lr = peak * min_lr_ratio (official CosineLrScheduler: 0.1)
    total_steps: int | None = None  # None: run.max_steps

    def __post_init__(self) -> None:
        _check_choice("scheduler", "name", self.name, ("cosine", "constant"))


@dataclass
class ParamRule:
    """One freeze / lr rule. Rules are applied in order; later rules override earlier ones.

    ``match`` entries are fnmatch globs on parameter names (``lm.model.*``) or regexes with
    a ``re:`` prefix (full match). ``rows=[start, end]`` scales the lr of a row slice of the
    matched parameters (dim 0, e.g. new text-embedding rows); such a rule may only set
    ``lr_scale``.
    """

    match: list[str]
    trainable: bool | None = None
    lr_scale: float | None = None
    weight_decay: float | None = None
    rows: list[int | None] | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if not self.match:
            raise ValueError("params.rules[].match must not be empty")
        if self.rows is not None:
            if len(self.rows) != 2:
                raise ValueError("params.rules[].rows must be [start, end]")
            if self.trainable is not None or self.weight_decay is not None:
                raise ValueError("a rule with rows may only set lr_scale")
            if self.lr_scale is None:
                raise ValueError("a rule with rows needs lr_scale")
        if self.lr_scale is not None and self.lr_scale < 0:
            raise ValueError("lr_scale must be >= 0")


@dataclass
class ParamsConfig:
    default_trainable: bool = True
    rules: list[ParamRule] = field(default_factory=list)
    # Modules (glob on module names) forced to eval() whenever the model is put in train().
    eval_modules: list[str] = field(default_factory=list)


@dataclass
class PrecisionConfig:
    """``mode``: compute precision. ``master_dtype``: dtype of trainable weights.

    ``master_dtype: fp32`` (default) promotes trainable parameters to fp32 before the
    optimizer is built (CuteTTS-jp R-020: AdamW on bf16 weights silently drops most
    updates). ``keep`` leaves them as loaded (A/B reproduction only).
    """

    mode: str = "bf16"  # fp32 | bf16 (autocast) | fp16 (autocast + GradScaler)
    master_dtype: str = "fp32"  # fp32 | keep
    model_dtype: str = "keep"  # keep | fp32 | bf16 (cast the whole model first)
    allow_tf32: bool = True
    fp16_init_scale: float = 2.0**16

    def __post_init__(self) -> None:
        _check_choice("precision", "mode", self.mode, ("fp32", "bf16", "fp16"))
        _check_choice("precision", "master_dtype", self.master_dtype, ("fp32", "keep"))
        _check_choice("precision", "model_dtype", self.model_dtype, ("keep", "fp32", "bf16"))


@dataclass
class NonFiniteConfig:
    max_consecutive: int = 10  # stop after this many consecutive skipped (NaN/Inf) steps


@dataclass
class UpdateGuardConfig:
    """Stops (or warns) when trainable modules stop moving (parameter_moved_ratio)."""

    min_moved_ratio: float = 0.5  # per trainable module group, fraction of elements changed
    patience: int = 3  # consecutive checks below threshold before acting
    action: str = "stop"  # stop | warn | off
    atol: float = 0.0  # an element counts as moved if |delta| > atol
    per_group_min: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_choice("update_guard", "action", self.action, ("stop", "warn", "off"))
        if self.patience < 1:
            raise ValueError("update_guard.patience must be >= 1")


@dataclass
class CheckpointConfig:
    dir: str | None = None  # None: <output_dir>/checkpoints
    every: int = 1000  # 0 disables periodic saving
    keep_last: int = 3
    model_state: str = "trainable"  # trainable | full
    save_at_end: bool = True
    save_on_sigterm: bool = True
    resume: str = "auto"  # auto | none | <path to checkpoint>

    def __post_init__(self) -> None:
        _check_choice("checkpoint", "model_state", self.model_state, ("trainable", "full"))
        if self.keep_last < 1:
            raise ValueError("checkpoint.keep_last must be >= 1")


@dataclass
class LogConfig:
    jsonl: bool = True
    tensorboard: bool = True  # silently skipped when tensorboard is not installed
    wandb: bool = False
    wandb_project: str = "hojo-tts-jp"
    wandb_run_name: str | None = None
    # name -> glob patterns on parameter names; empty: group by top-level module name
    module_groups: dict[str, list[str]] = field(default_factory=dict)
    module_stats_every: int | None = None  # None: every log step


@dataclass
class EvalConfig:
    every: int = 0  # 0 disables periodic evaluation
    at_end: bool = True
    main_process_only: bool = True
    hooks: list[TargetSpec] = field(default_factory=list)


@dataclass
class DistributedConfig:
    enabled: bool | None = None  # None: on when WORLD_SIZE > 1 (torchrun)
    backend: str | None = None  # None: nccl on CUDA, gloo otherwise
    find_unused_parameters: bool = False


@dataclass
class TrainConfig:
    model: TargetSpec
    loss: TargetSpec
    data: DataConfig
    device: str = "auto"  # auto | cuda | cuda:N | mps | cpu
    transforms: list[TargetSpec] = field(default_factory=list)  # e.g. LoRA injection
    run: RunConfig = field(default_factory=RunConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    params: ParamsConfig = field(default_factory=ParamsConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    nonfinite: NonFiniteConfig = field(default_factory=NonFiniteConfig)
    update_guard: UpdateGuardConfig = field(default_factory=UpdateGuardConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    log: LogConfig = field(default_factory=LogConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)


_converter = cattrs.Converter(forbid_extra_keys=True)


def _flatten_errors(exc: BaseException) -> list[str]:
    if not isinstance(exc, cattrs.BaseValidationError):
        return [str(exc)]
    msgs: list[str] = []
    with_notes, without_notes = exc.group_exceptions()
    for sub, note in with_notes:
        path = getattr(note, "name", None)
        if path is None:
            path = getattr(note, "index", "")
        msgs.extend(f"{path}: {m}" if path != "" else m for m in _flatten_errors(sub))
    for sub in without_notes:
        msgs.extend(_flatten_errors(sub))
    return msgs


def config_from_dict(raw: Mapping[str, Any]) -> TrainConfig:
    try:
        return _converter.structure(dict(raw), TrainConfig)
    except (cattrs.BaseValidationError, ValueError, TypeError, KeyError) as exc:
        raise ValueError("invalid training config: " + "; ".join(_flatten_errors(exc))) from exc


def config_to_dict(cfg: TrainConfig) -> dict[str, Any]:
    def convert(obj: Any) -> Any:
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {f.name: convert(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        if isinstance(obj, list | tuple):
            return [convert(v) for v in obj]
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj

    out: dict[str, Any] = convert(cfg)
    return out


def apply_overrides(raw: Mapping[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``a.b.c=value`` overrides; values are parsed as YAML (``1e-3``, ``[1,2]``, ``true``)."""
    out = copy.deepcopy(dict(raw))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, value = item.split("=", 1)
        parts = key.strip().split(".")
        node = out
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[parts[-1]] = yaml.safe_load(value)
    return out


def load_config_dict(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return raw


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> TrainConfig:
    return config_from_dict(apply_overrides(load_config_dict(path), overrides))


def dump_config(cfg: TrainConfig, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False, allow_unicode=True)
