"""Model-agnostic training loop.

Responsibilities: device / DDP setup, freezing and param groups, fp32 master weights,
autocast / GradScaler, gradient accumulation and clipping, NaN/Inf skipping, per-module
diagnostics (grad norm, update ratio, parameter_moved_ratio), atomic checkpoints with exact
resume, SIGTERM handling, logging and evaluation hooks. The loss is a plugin.
"""

from __future__ import annotations

import contextlib
import functools
import math
import signal
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

import torch
from loguru import logger
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_

from hojo_jp.train import distributed, platform
from hojo_jp.train.checkpoint import (
    CheckpointManager,
    git_info,
    load_model_state,
    model_state_for_save,
)
from hojo_jp.train.config import TrainConfig, config_to_dict, dump_config
from hojo_jp.train.data import (
    ResumableLoader,
    ShuffledBatchSampler,
    TrainData,
    dataset_length,
    infer_batch_size,
    move_to_device,
)
from hojo_jp.train.hooks import EvalContext, EvalHook
from hojo_jp.train.loggers import MultiLogger, Scalar, build_loggers
from hojo_jp.train.loss import LossModule, validate_loss_output
from hojo_jp.train.metrics import (
    ModuleGroups,
    MovedRatioGuard,
    UpdateTracker,
    grad_norms_by_group,
)
from hojo_jp.train.optim import build_optimizer, build_scheduler
from hojo_jp.train.params import (
    RowLrScaler,
    apply_trainable,
    build_param_groups,
    resolve_params,
    set_eval_modules,
    summarize,
)
from hojo_jp.train.precision import apply_param_dtypes, make_policy, warn_low_precision_trainable
from hojo_jp.train.registry import import_object

ModelTransform = Callable[[nn.Module], nn.Module]
CHECKPOINT_FORMAT = 1
_REPO_DIR = Path(__file__).resolve().parents[2]


@dataclass
class FitResult:
    status: str  # completed | preempted | diverged | stalled
    step: int
    nonfinite_total: int
    last_checkpoint: Path | None


class Trainer:
    def __init__(
        self,
        cfg: TrainConfig,
        *,
        model: nn.Module | None = None,
        loss_fn: LossModule | None = None,
        data: Any = None,
        eval_hooks: Sequence[EvalHook] | None = None,
        transforms: Sequence[ModelTransform] | None = None,
    ) -> None:
        self.cfg = cfg
        hint = (
            "cuda"
            if torch.cuda.is_available() and cfg.device.startswith(("auto", "cuda"))
            else "cpu"
        )
        self.dist = distributed.init_distributed(
            cfg.distributed.enabled, hint, cfg.distributed.backend
        )
        self.device = platform.select_device(
            cfg.device, self.dist.local_rank if self.dist.enabled else None
        )
        platform.configure_backends(self.device, cfg.precision.allow_tf32)
        platform.seed_everything(cfg.run.seed + self.dist.rank)
        self.output_dir = Path(cfg.run.output_dir)
        if self.dist.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        # --- model, transforms (LoRA etc.), freezing, dtypes ---
        if model is None:
            model = import_object(cfg.model.target)(**cfg.model.kwargs)
        assert model is not None
        for transform in self._build_transforms(transforms):
            model = transform(model)
        self.assignments = resolve_params(model, cfg.params, cfg.optim.weight_decay)
        apply_trainable(model, self.assignments)
        self.dtype_report = apply_param_dtypes(model, cfg.precision)
        model.to(self.device)
        warn_low_precision_trainable(model)
        self.model: nn.Module = model
        self._set_train_mode()

        # --- optimization ---
        groups = build_param_groups(self.assignments, cfg.optim.lr)
        self.group_names = [g["name"] for g in groups]
        self.trainable_params = [p for g in groups for p in g["params"]]
        self.optimizer = build_optimizer(groups, cfg.optim, self.device)
        self.scheduler = build_scheduler(self.optimizer, cfg.scheduler, cfg.run.max_steps)
        self.policy = make_policy(cfg.precision, self.device)
        self.scaler = self.policy.make_scaler()
        self.row_scaler = RowLrScaler.from_assignments(self.assignments)

        # --- diagnostics ---
        self.module_groups = ModuleGroups(cfg.log.module_groups)
        self.tracker = UpdateTracker(
            self.module_groups,
            atol=cfg.update_guard.atol,
            excluded_rows=self.row_scaler.zero_rows() if self.row_scaler else None,
        )
        self.guard = MovedRatioGuard(
            cfg.update_guard.min_moved_ratio,
            cfg.update_guard.patience,
            cfg.update_guard.per_group_min,
        )

        # --- DDP ---
        self.train_model: nn.Module = self.model
        if self.dist.enabled:
            self.train_model = DistributedDataParallel(
                self.model,
                device_ids=[self.device.index] if platform.is_cuda(self.device) else None,
                find_unused_parameters=cfg.distributed.find_unused_parameters,
            )

        # --- loss, data, hooks ---
        if loss_fn is None:
            loss_fn = import_object(cfg.loss.target)(**cfg.loss.kwargs)
        assert loss_fn is not None
        if isinstance(loss_fn, nn.Module):
            loss_fn.to(self.device)
        self.loss_fn: LossModule = loss_fn
        self.loader = self._build_loader(data)
        self.eval_hooks: list[EvalHook] = (
            list(eval_hooks)
            if eval_hooks is not None
            else [import_object(h.target)(**h.kwargs) for h in cfg.eval.hooks]
        )

        # --- state ---
        self.step = 0
        self.nonfinite_total = 0
        self.nonfinite_consecutive = 0
        self.samples_seen = 0
        self.resumed_from: Path | None = None
        self.last_checkpoint: Path | None = None
        self.git = git_info(_REPO_DIR)
        self.ckpt = CheckpointManager(
            cfg.checkpoint.dir or self.output_dir / "checkpoints", cfg.checkpoint.keep_last
        )
        self._stop_requested = False
        self._log: MultiLogger = MultiLogger([])
        self._maybe_resume()

    # ------------------------------------------------------------------ setup helpers
    def _build_transforms(
        self, transforms: Sequence[ModelTransform] | None
    ) -> list[ModelTransform]:
        if transforms is not None:
            return list(transforms)
        out: list[ModelTransform] = []
        for spec in self.cfg.transforms:
            fn = import_object(spec.target)
            out.append(functools.partial(fn, **spec.kwargs))
        return out

    def _set_train_mode(self) -> None:
        self.model.train()
        set_eval_modules(self.model, self.cfg.params.eval_modules)

    def _build_loader(self, data: Any) -> ResumableLoader:
        cfg = self.cfg
        if data is None:
            data = import_object(cfg.data.target)(**cfg.data.kwargs)
        td = data if isinstance(data, TrainData) else TrainData(dataset=data)
        sampler_kwargs: dict[str, Any] = {
            "shuffle": cfg.data.shuffle,
            "drop_last": cfg.data.drop_last,
            "seed": cfg.run.seed,
            "rank": self.dist.rank,
            "world_size": self.dist.world_size,
        }
        if td.batch_sampler_factory is not None:
            sampler = td.batch_sampler_factory(batch_size=cfg.data.batch_size, **sampler_kwargs)
        else:
            sampler = ShuffledBatchSampler(
                dataset_length(td.dataset), cfg.data.batch_size, **sampler_kwargs
            )
        pin = cfg.data.pin_memory
        if pin is None:
            pin = platform.default_pin_memory(self.device)
        return ResumableLoader(
            td.dataset,
            sampler,
            seed=cfg.run.seed,
            collate_fn=td.collate_fn,
            num_workers=cfg.data.num_workers,
            pin_memory=pin,
        )

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict[str, Any]:
        return {
            "format_version": CHECKPOINT_FORMAT,
            "step": self.step,
            "model": model_state_for_save(self.model, self.cfg.checkpoint.model_state),
            "model_state_mode": self.cfg.checkpoint.model_state,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": platform.get_rng_state(self.device),
            "data": self.loader.state_dict(),
            "counters": {
                "nonfinite_total": self.nonfinite_total,
                "nonfinite_consecutive": self.nonfinite_consecutive,
                "samples_seen": self.samples_seen,
                "guard": self.guard.state_dict(),
            },
            "config": config_to_dict(self.cfg),
            "git": self.git,
            "world_size": self.dist.world_size,
            "torch_version": torch.__version__,
            "saved_at": time.time(),
        }

    def save_checkpoint(self) -> Path | None:
        path: Path | None = None
        if self.dist.is_main:
            path = self.ckpt.save(self.state_dict(), self.step)
            self.last_checkpoint = path
            self._log.log({"event": "checkpoint", "path": str(path)}, self.step, "event")
            logger.info("saved checkpoint {}", path)
        distributed.barrier(self.dist)
        return path

    def _maybe_resume(self) -> None:
        spec = self.cfg.checkpoint.resume
        if spec == "none":
            return
        path = self.ckpt.latest() if spec == "auto" else Path(spec)
        if path is None:
            return
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint.resume: {path} does not exist")
        state = CheckpointManager.load(path)
        load_model_state(self.model, state["model"], state["model_state_mode"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.loader.load_state_dict(state["data"])
        counters = state["counters"]
        self.nonfinite_total = int(counters["nonfinite_total"])
        self.nonfinite_consecutive = int(counters["nonfinite_consecutive"])
        self.samples_seen = int(counters["samples_seen"])
        self.guard.load_state_dict(counters.get("guard", {}))
        self.step = int(state["step"])
        if self.dist.rank == 0:
            platform.set_rng_state(state["rng"], self.device)
        else:  # only rank 0's RNG is stored; other ranks get a fresh deterministic seed
            platform.seed_everything(self.cfg.run.seed + self.dist.rank + 1000003 * self.step)
        self.resumed_from = path
        self._warn_config_drift(state.get("config", {}))
        logger.info("resumed from {} at step {}", path, self.step)

    def _warn_config_drift(self, saved: Mapping[str, Any]) -> None:
        now = config_to_dict(self.cfg)
        ignore = {"run", "checkpoint", "log", "eval"}
        changed = [k for k in now if k not in ignore and saved.get(k) != now[k]]
        if changed:
            logger.warning("config differs from checkpoint in sections: {}", changed)

    # ------------------------------------------------------------------ signals
    def request_stop(self) -> None:
        self._stop_requested = True

    def _on_sigterm(self, signum: int, frame: FrameType | None) -> None:
        del signum, frame
        logger.warning("SIGTERM received: will save a checkpoint and stop after this step")
        self._stop_requested = True

    @contextlib.contextmanager
    def _sigterm_handler(self) -> Any:
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, self._on_sigterm)
        try:
            yield
        finally:
            signal.signal(signal.SIGTERM, previous)

    # ------------------------------------------------------------------ evaluation
    def run_eval(self) -> dict[str, float]:
        cfg = self.cfg.eval
        results: dict[str, float] = {}
        if not self.eval_hooks:
            return results
        if cfg.main_process_only and not self.dist.is_main:
            distributed.barrier(self.dist)
            return results
        rng = platform.get_rng_state(self.device)
        ctx = EvalContext(
            step=self.step,
            model=self.model,
            device=self.device,
            precision=self.policy,
            output_dir=self.output_dir / "eval" / f"step-{self.step:08d}",
            is_main_process=self.dist.is_main,
            config=config_to_dict(self.cfg),
        )
        self.model.eval()
        try:
            with torch.no_grad():
                for hook in self.eval_hooks:
                    out = hook(ctx)
                    if out:
                        results.update({f"eval/{k}": float(v) for k, v in out.items()})
        finally:
            platform.set_rng_state(rng, self.device)
            self._set_train_mode()
        if results:
            self._log.log(dict(results), self.step, "eval")
        distributed.barrier(self.dist)
        return results

    # ------------------------------------------------------------------ training
    def _batch_size(self, batch: Any) -> int:
        fn = getattr(self.loss_fn, "batch_size", None)
        if callable(fn):
            return int(fn(batch))
        return infer_batch_size(batch)

    def train_step(self, collect_stats: bool) -> dict[str, Scalar]:
        """One optimizer step (``grad_accum_steps`` micro-batches). Returns step metrics."""
        cfg = self.cfg
        accum = cfg.optim.grad_accum_steps
        t0 = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        sums: dict[str, torch.Tensor] = {}
        n_samples = 0
        for i in range(accum):
            batch = self.loader.next_batch()
            n_samples += self._batch_size(batch)
            batch = move_to_device(batch, self.device, non_blocking=self.loader.pin_memory)
            no_sync = (
                self.train_model.no_sync()
                if isinstance(self.train_model, DistributedDataParallel) and i < accum - 1
                else contextlib.nullcontext()
            )
            with no_sync:
                with self.policy.autocast():
                    out = self.loss_fn(self.train_model, batch)
                total = validate_loss_output(out)
                self.scaler.scale(total.float() / accum).backward()
            for k, v in out.items():
                v = v.detach().float().reshape(())
                sums[k] = sums[k] + v if k in sums else v

        self.scaler.unscale_(self.optimizer)
        metrics: dict[str, Scalar] = {}
        if collect_stats:
            metrics.update(grad_norms_by_group(self.model, self.module_groups))
        max_norm = cfg.optim.grad_clip if cfg.optim.grad_clip > 0 else math.inf
        grad_norm = clip_grad_norm_(self.trainable_params, max_norm)
        loss_total = sums["total"] / accum
        finite = bool(torch.isfinite(loss_total).item() and torch.isfinite(grad_norm).item())
        finite = not distributed.any_flag(not finite, self.dist, self.device)

        lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
        if finite:
            if collect_stats:
                self.tracker.snapshot(self.model)
            if self.row_scaler is not None:
                self.row_scaler.before_step()
            self.scaler.step(self.optimizer)
            if self.row_scaler is not None:
                self.row_scaler.after_step()
            if self.tracker.active:
                metrics.update(self.tracker.compute())
            self.nonfinite_consecutive = 0
        else:
            self.optimizer.zero_grad(set_to_none=True)
            self.nonfinite_total += 1
            self.nonfinite_consecutive += 1
            logger.warning(
                "non-finite loss/grad at step {} (loss={}, grad_norm={}); update skipped",
                self.step + 1,
                float(loss_total),
                float(grad_norm),
            )
        loss_scale = float(self.scaler.get_scale()) if self.scaler.is_enabled() else None
        self.scaler.update()
        self.scheduler.step()
        self.step += 1
        self.samples_seen += n_samples * self.dist.world_size

        platform.synchronize(self.device)
        dt = time.perf_counter() - t0
        metrics.update({f"loss/{k}": float(v / accum) for k, v in sums.items()})
        group0 = self.optimizer.param_groups[0]
        metrics["lr"] = lrs[0] / group0["lr_scale"] if group0["lr_scale"] else lrs[0]
        if len(lrs) > 1:
            metrics.update({f"lr/{n}": lr for n, lr in zip(self.group_names, lrs, strict=True)})
        metrics["grad_norm"] = float(grad_norm)
        metrics["skipped"] = 0 if finite else 1
        metrics["nonfinite_total"] = self.nonfinite_total
        metrics["nonfinite_consecutive"] = self.nonfinite_consecutive
        metrics["step_time_s"] = dt
        metrics["steps_per_s"] = 1.0 / dt if dt > 0 else 0.0
        metrics["samples_per_s"] = n_samples * self.dist.world_size / dt if dt > 0 else 0.0
        metrics["samples_seen"] = self.samples_seen
        metrics["epoch"] = self.loader.epoch
        peak = platform.peak_memory_bytes(self.device)
        metrics["peak_mem_mb"] = None if peak is None else peak / 2**20
        if loss_scale is not None:
            metrics["loss_scale"] = loss_scale
        return metrics

    def _check_guard(self, metrics: Mapping[str, Scalar]) -> bool:
        """Returns True when training must stop (update_guard.action == stop)."""
        gcfg = self.cfg.update_guard
        if gcfg.action == "off":
            return False
        moved = {
            k: float(v)
            for k, v in metrics.items()
            if k.startswith("moved_ratio/") and isinstance(v, int | float)
        }
        tripped = self.guard.update(moved)
        if not tripped:
            return False
        detail = {g: moved[f"moved_ratio/{g}"] for g in tripped}
        logger.warning(
            "update_guard: trainable groups barely move (parameter_moved_ratio {}); "
            "bf16/fp16 weights updated in place? (R-020). action={}",
            detail,
            gcfg.action,
        )
        self._log.log(
            {"event": "update_guard", "groups": ",".join(tripped), "action": gcfg.action},
            self.step,
            "event",
        )
        return gcfg.action == "stop"

    def fit(self) -> FitResult:
        cfg = self.cfg
        self._log = build_loggers(
            self.output_dir,
            jsonl=cfg.log.jsonl,
            tensorboard=cfg.log.tensorboard,
            wandb=cfg.log.wandb,
            wandb_project=cfg.log.wandb_project,
            wandb_run_name=cfg.log.wandb_run_name,
            config=config_to_dict(cfg),
            enabled=self.dist.is_main,
        )
        if self.dist.is_main:
            dump_config(cfg, self.output_dir / "config.yaml")
        platform.reset_peak_memory(self.device)
        start: dict[str, Scalar] = {
            "event": "start",
            "device": str(self.device),
            "precision": cfg.precision.mode,
            "world_size": self.dist.world_size,
            "resumed_from": str(self.resumed_from) if self.resumed_from else None,
            "git_commit": self.git.get("commit"),
            "upcast_params": self.dtype_report["upcast_params"],
        }
        start.update(summarize(self.assignments))
        self._log.log(start, self.step, "event")

        status = "completed"
        stats_every = cfg.log.module_stats_every or cfg.run.log_every
        last_eval = last_save = -1
        try:
            with self._sigterm_handler():
                while self.step < cfg.run.max_steps:
                    next_step = self.step + 1
                    is_last = next_step == cfg.run.max_steps
                    collect = next_step % stats_every == 0 or is_last
                    metrics = self.train_step(collect_stats=collect)
                    log_now = self.step % cfg.run.log_every == 0 or is_last
                    if log_now or metrics["skipped"]:
                        self._log.log(metrics, self.step, "train")
                        if log_now:
                            logger.info(
                                "step {} loss {:.4f} lr {:.3g} grad {:.3g} ({:.2f}s)",
                                self.step,
                                metrics["loss/total"],
                                metrics["lr"],
                                metrics["grad_norm"],
                                metrics["step_time_s"],
                            )
                    if self.nonfinite_consecutive >= cfg.nonfinite.max_consecutive:
                        status = "diverged"
                        self._log.log({"event": "diverged"}, self.step, "event")
                        logger.error(
                            "{} consecutive non-finite steps; stopping",
                            self.nonfinite_consecutive,
                        )
                        break
                    if collect and self._check_guard(metrics):
                        status = "stalled"
                        break
                    if cfg.eval.every and self.step % cfg.eval.every == 0:
                        self.run_eval()
                        last_eval = self.step
                    if cfg.checkpoint.every and self.step % cfg.checkpoint.every == 0:
                        self.save_checkpoint()
                        last_save = self.step
                    if distributed.any_flag(self._stop_requested, self.dist, self.device):
                        status = "preempted"
                        if cfg.checkpoint.save_on_sigterm and last_save != self.step:
                            self.save_checkpoint()
                            last_save = self.step
                        self._log.log({"event": "preempted"}, self.step, "event")
                        break
                if status == "completed":
                    if cfg.eval.at_end and last_eval != self.step:
                        self.run_eval()
                    if cfg.checkpoint.save_at_end and last_save != self.step:
                        self.save_checkpoint()
            self._log.log({"event": "end", "status": status}, self.step, "event")
        finally:
            self._log.close()
            distributed.cleanup(self.dist)
        return FitResult(status, self.step, self.nonfinite_total, self.last_checkpoint)
