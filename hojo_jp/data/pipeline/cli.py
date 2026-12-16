"""``python -m hojo_jp.data.pipeline --config configs/data/xxx.yaml``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hojo_jp.data.pipeline.config import STAGE_ORDER, config_sha256, load_config

__all__ = ["format_summary", "main"]


def format_summary(summary: dict[str, Any]) -> str:
    """Human-readable throughput / acceptance table."""

    def f(x: Any, spec: str = ".3f") -> str:
        return "-" if x is None else format(x, spec)

    lines = [
        f"shards={summary['shards']} inputs={summary['n_input']} accepted={summary['n_accepted']}"
        f" ({f(summary['acceptance_rate'], '.1%')} of utterances,"
        f" {f(summary['accepted_hours_rate'], '.1%')} of hours)",
        f"input {f(summary['input_hours'])} h -> accepted {f(summary['accepted_hours'])} h;"
        f" wall {f(summary['wall_sec'], '.1f')} s ="
        f" {f(summary['wall_sec_per_input_hour'], '.1f')} s per input hour"
        f" (RTF {f(summary['real_time_factor'], '.4f')})",
        f"{'stage':<10}{'reached':>9}{'rejected':>9}{'pass':>8}{'s/h':>10}  reasons",
    ]
    for st in summary["stages"]:
        lines.append(
            f"{st['stage']:<10}{st['reached']:>9}{st['rejected']:>9}"
            f"{f(st['pass_rate'], '.1%'):>8}{f(st['sec_per_input_hour'], '.1f'):>10}  "
            + ", ".join(f"{k}={v}" for k, v in sorted(st["reasons"].items()))
        )
    lines.append(
        f"source {f(summary['source_sec'], '.1f')} s, write {f(summary['write_sec'], '.1f')} s"
    )
    detail = summary.get("stage_detail_seconds") or {}
    if detail:
        hours = summary.get("input_hours") or 0.0
        lines.append(
            "detail (s/h): "
            + ", ".join(
                f"{k} {v / hours:.1f}" if hours else f"{k} {v:.1f}s"
                for k, v in sorted(detail.items())
            )
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m hojo_jp.data.pipeline", description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output-dir", help="override output_dir")
    p.add_argument("--limit-hours", type=float, help="stop after this many input hours")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--worker-index", type=int, default=0)
    p.add_argument("--summary-only", action="store_true", help="only re-summarize existing shards")
    p.add_argument(
        "--num-threads",
        help="torch / onnxruntime intra-op threads (default runtime.num_threads or auto = "
        "CPUs of the cgroup quota // --num-workers)",
    )
    p.add_argument(
        "--cuda-memory-fraction",
        type=float,
        help="cap of this process's share of GPU memory (default runtime.cuda_memory_fraction)",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        help="log progress every N inputs (default runtime.progress_every or 500; 0 = off)",
    )
    p.add_argument(
        "--source-shards",
        help="comma-separated source shards to read (e.g. gol game ids); overrides source.shards",
    )
    p.add_argument(
        "--shard-id-base",
        type=int,
        default=0,
        help="first output shard id (append to an output_dir that already has shards)",
    )
    p.add_argument(
        "--postprocess",
        action="store_true",
        help="after all shards: dedup, speaker clustering and train/val/test split",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cfg, raw = load_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
        raw = {**raw, "output_dir": args.output_dir}
    if args.limit_hours is not None:
        cfg.limit_hours = args.limit_hours
    if args.source_shards:
        shards = [s for s in args.source_shards.split(",") if s]
        cfg.source = {**cfg.source, "shards": shards}
        raw = {**raw, "source": {**dict(raw.get("source") or {}), "shards": shards}}
    out = Path(cfg.output_dir)
    stage_names = [s for s in STAGE_ORDER if cfg.stage_enabled(s)]

    from hojo_jp.data.pipeline.runner import code_version, summarize

    if args.postprocess:
        from hojo_jp.data.pipeline.postprocess import postprocess

        report = postprocess(out, cfg.runtime.get("postprocess", {}))
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        return 0

    if args.summary_only:
        stats = [
            json.loads(p.read_text("utf-8")) for p in sorted((out / "shards").glob("*.done.json"))
        ]
        summary = summarize(stats, stage_names)
    else:
        from hojo_jp.data.pipeline import runtime
        from hojo_jp.data.pipeline.inputs import iter_source
        from hojo_jp.data.pipeline.runner import build_stages, run

        threads = args.num_threads or cfg.runtime.get("num_threads", "auto")
        if isinstance(threads, str) and threads.isdigit():
            threads = int(threads)
        runtime.configure_threads(threads, num_workers=args.num_workers)
        fraction = args.cuda_memory_fraction
        if fraction is None:
            fraction = cfg.runtime.get("cuda_memory_fraction")
        runtime.configure_cuda_memory(fraction)
        stages = build_stages(cfg)
        summary = run(
            cfg,
            source=iter_source(cfg.source),
            stages=stages,
            raw_config=raw,
            config_sha256=config_sha256(raw),
            code=code_version(Path(__file__).resolve().parents[3]),
            num_workers=args.num_workers,
            worker_index=args.worker_index,
            progress_every=args.progress_every,
            shard_id_base=args.shard_id_base,
        )
    (out / "stats").mkdir(parents=True, exist_ok=True)
    name = "summary.json" if args.num_workers == 1 else f"summary.worker{args.worker_index}.json"
    (out / "stats" / name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
