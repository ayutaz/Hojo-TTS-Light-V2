"""``python -m hojo_jp.eval`` -- run an evaluation or compare reports.

Examples::

    # evaluate a directory of synthesized wavs ({id}.wav) or call a synthesizer
    python -m hojo_jp.eval --config configs/eval/mac_smoke.yaml
    python -m hojo_jp.eval --config configs/eval/cutetts_compat.yaml --set limit=20

    # one table with several systems (paired differences vs the first)
    python -m hojo_jp.eval --compare runs/eval/a/report.json runs/eval/b/report.json \\
        --metric cer_reading --metric cer --group subset:in_domain --out cmp.md

    # bring a CuteTTS-jp metrics.json into the same table
    python -m hojo_jp.eval --import-cutetts metrics.json --frontend accent --out cutetts.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml


def _parse_set(values: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in values:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        out[key] = yaml.safe_load(raw)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m hojo_jp.eval", description=__doc__.split("\n")[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", help="YAML run config (configs/eval/*.yaml)")
    g.add_argument("--compare", nargs="+", metavar="REPORT", help="report.json files")
    g.add_argument("--import-cutetts", metavar="METRICS_JSON", help="CuteTTS-jp metrics.json")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a top-level config key (YAML value)",
    )
    p.add_argument("--metric", action="append", help="metrics for --compare")
    p.add_argument(
        "--group", help="compare within a group, e.g. subset:in_domain or category:number"
    )
    p.add_argument("--frontend", help="input frontend of the imported CuteTTS-jp run (required)")
    p.add_argument("--name", help="system name for --import-cutetts")
    p.add_argument("--out", help="output path for --compare (.md) / --import-cutetts (.json)")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config:
        from .config import load_config
        from .runner import run_evaluation

        cfg = load_config(args.config, _parse_set(args.set))
        report = run_evaluation(cfg, log=None if args.quiet else print)
        overall = report["summary"]["overall"]
        for m in ("cer_reading", "cer", "kana_cer"):
            st = overall.get(m) or {}
            if st.get("n"):
                lo, hi = st["ci95"]
                print(
                    f"{m}: {100 * st['mean']:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}] (n={st['n']})"
                )
        return 0

    from .report import compare_reports, import_cutetts_metrics, load_report

    if args.compare:
        reports = [load_report(p) for p in args.compare]
        md = compare_reports(
            reports, metrics=tuple(args.metric or ("cer_reading", "cer")), group=args.group
        )
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
        print(md)
        return 0

    if not args.frontend:
        print(
            "--import-cutetts needs --frontend (none / accent / kana_full / yomi ...)",
            file=sys.stderr,
        )
        return 2
    rep = import_cutetts_metrics(args.import_cutetts, frontend=args.frontend, name=args.name)
    text = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0
