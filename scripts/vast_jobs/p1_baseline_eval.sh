#!/usr/bin/env bash
# EXP-001: 学習前の公開モデルの日本語ベースライン（入力 4 通り）。data/eval/ の派生セットは Mac で作って送る。
set -uo pipefail
for c in p1_baseline p1_baseline_kana p1_baseline_C p1_baseline_D; do
  echo "== $c"
  .venv/bin/python -m hojo_jp.eval --config "configs/eval/$c.yaml" || echo "$c failed"
done
grep -h -A3 "Headline\|cer_reading" runs/eval/exp001-*/report.md | head -40
