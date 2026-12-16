"""Build the JSUT basic5000 EvalSet (text + hand-checked kana) from jsut-label.

Usage (from anywhere; paths default to the repository's git-ignored ``data/``)::

    .venv/bin/python eval_sets/jsut_basic5000/fetch.py
    .venv/bin/python eval_sets/jsut_basic5000/fetch.py --limit 200 --seed 0 \
        --out data/eval/jsut_basic5000_200.json

All logic lives in :mod:`hojo_jp.eval.sets.jsut`; see README.md in this directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hojo_jp.eval.sets import jsut  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(
        jsut.main(
            default_out=REPO_ROOT / jsut.DEFAULT_OUT,
            default_cache=REPO_ROOT / jsut.DEFAULT_CACHE,
        )
    )
