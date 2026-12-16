"""Build ``jvs_unseen_v1.json`` from a locally extracted JVS ver1 (audio is not copied).

Usage (from the repository root)::

    .venv/bin/python eval_sets/jvs_unseen_v1/build.py --jvs-root data/raw/jvs/jvs_ver1

All selection logic lives in :mod:`hojo_jp.eval.sets.jvs`; this is only a thin entry point.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hojo_jp.eval.manifest import save_reference_set
from hojo_jp.eval.sets.jvs import DEFAULT_SEED, build_jvs_reference_set, summarize

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jvs-root", type=Path, default=REPO / "data/raw/jvs/jvs_ver1")
    ap.add_argument("--out", type=Path, default=HERE / "jvs_unseen_v1.json")
    ap.add_argument("--speakers-per-gender", type=int, default=10)
    ap.add_argument("--clips-per-bucket", type=int, default=1)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument(
        "--exclude-speaker",
        action="append",
        default=[],
        help="JVS speaker id to leave out (e.g. one known to be in the training data); repeatable",
    )
    ap.add_argument("--no-text", action="store_true", help="omit transcripts from the manifest")
    args = ap.parse_args(argv)

    ref = build_jvs_reference_set(
        args.jvs_root,
        speakers_per_gender=args.speakers_per_gender,
        seed=args.seed,
        clips_per_bucket=args.clips_per_bucket,
        include_text=not args.no_text,
        exclude_speakers=tuple(args.exclude_speaker),
    )
    save_reference_set(ref, args.out)
    print(f"wrote {args.out} ({len(ref.clips)} clips, content_sha256={ref.content_sha256()})")
    print(f"per gender/bucket: {dict(summarize(ref))}")
    print(f"speakers: {ref.meta['selected_speakers']}  skipped: {ref.meta['skipped_speakers']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
