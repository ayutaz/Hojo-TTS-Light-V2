#!/usr/bin/env bash
# EXP-001 の残り（片仮名・C 案・D 案の入力）。
set -uo pipefail
for c in p1_baseline_kana p1_baseline_C p1_baseline_D; do
  echo "== $c"
  .venv/bin/python -m hojo_jp.eval --config "configs/eval/$c.yaml" || echo "$c failed"
done
