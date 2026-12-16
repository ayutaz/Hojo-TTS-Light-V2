"""``python -m hojo_jp.train --config configs/train/xxx.yaml [--override a.b=c ...]``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from hojo_jp.train.config import load_config

EXIT_CODES = {"completed": 0, "diverged": 3, "stalled": 4, "preempted": 75}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m hojo_jp.train", description=__doc__)
    p.add_argument("--config", required=True, help="YAML config")
    p.add_argument(
        "--override",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="dotted overrides parsed as YAML, e.g. optim.lr=1e-4 run.max_steps=10",
    )
    p.add_argument("--resume", default=None, help="auto | none | <checkpoint path>")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = list(args.override)
    if args.resume is not None:
        overrides.append(f"checkpoint.resume={args.resume}")
    cfg = load_config(args.config, overrides)

    from hojo_jp.train.trainer import Trainer  # heavy imports after argument parsing

    result = Trainer(cfg).fit()
    return EXIT_CODES.get(result.status, 1)
