"""``python -m hojo_jp.rl --config configs/rl/j1_grow.yaml [--override a.b=c ...] [--resume ...]``.

The config is a normal ``hojo_jp.train`` config (same strict schema, same trainer, checkpoints,
resume, SIGTERM handling, evaluation hooks). The only differences from ``python -m hojo_jp.train``:

* the reference model of the W2 term is built here by calling ``model.target`` a second time
  (same ``init``), frozen, and handed to the loss as ``reference_model``;
* ``loss.kwargs.log_dir`` defaults to ``run.output_dir`` (``rl_rollouts.jsonl``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from hojo_jp.train.config import TrainConfig, load_config

EXIT_CODES = {"completed": 0, "diverged": 3, "stalled": 4, "preempted": 75}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m hojo_jp.rl", description=__doc__)
    p.add_argument("--config", required=True, help="YAML config (configs/rl/*.yaml)")
    p.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--resume", default=None, help="auto | none | <checkpoint path>")
    return p.parse_args(argv)


def build_trainer(cfg: TrainConfig, **trainer_kwargs: Any) -> Any:
    """Policy, frozen reference, loss and the ordinary :class:`Trainer`."""
    from hojo_jp.rl.model import freeze_reference
    from hojo_jp.train.registry import import_object
    from hojo_jp.train.trainer import Trainer

    build = import_object(cfg.model.target)
    model = build(**cfg.model.kwargs)
    loss_kwargs = dict(cfg.loss.kwargs)
    loss_kwargs.setdefault("log_dir", cfg.run.output_dir)
    beta = float(loss_kwargs.get("beta_w2", 1.0))
    reference = freeze_reference(build(**cfg.model.kwargs)) if beta > 0 else None
    loss = import_object(cfg.loss.target)(reference_model=reference, **loss_kwargs)
    return Trainer(cfg, model=model, loss_fn=loss, **trainer_kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = list(args.override)
    if args.resume is not None:
        overrides.append(f"checkpoint.resume={args.resume}")
    cfg = load_config(args.config, overrides)
    result = build_trainer(cfg).fit()
    return EXIT_CODES.get(result.status, 1)
