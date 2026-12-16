#!/usr/bin/env bash
# Phase 2: まとめた data_dir のテキストをインスタンス上の Mecari で解析し、text/ を書く。
# pymecari 0.1.0 から PyPI に manylinux の wheel がある（2026-12-16 公開）ので、Linux でもビルド不要。
# Mac との往復版は scripts/p2_mecari_roundtrip.sh（手順は同じ。転送が要らない分こちらが速い）。
#   python -m tools.vast run --session p2mecari <id> -- env DATA=/workspace/data/p2/merged \
#       bash scripts/vast_jobs/p2_mecari_remote.sh
# 環境変数: DATA（必須）、STYLE（既定 D）、READINGS（既定 1）、WORKERS（既定は CPU 数）
set -euo pipefail
PY="${PYTHON:-.venv/bin/python}"
DATA="${DATA:?DATA を指定する}"
STYLE="${STYLE:-D}"
WORK="$DATA/mecari"
mkdir -p "$WORK"
"$PY" -c "import pymecari" 2>/dev/null || /root/.local/bin/uv pip install --python "$PY" "pymecari==0.1.0"
t0=$(date +%s)
echo "== 1. export-text"
"$PY" -m hojo_jp.data.merge export-text "$DATA" --out "$WORK/input.jsonl"
wc -l "$WORK/input.jsonl"
echo "== 2. Mecari (style $STYLE)"
batch=(jsonl "$WORK/input.jsonl" "$WORK/analysed.jsonl" --id-field utterance_id
  --text-field text_raw --compare-field text_normalized --style "$STYLE")
[ "${READINGS:-1}" = 1 ] && batch+=(--readings)
[ -n "${WORKERS:-}" ] && batch+=(--workers "$WORKERS")
"$PY" -m hojo_jp.text.batch "${batch[@]}"
echo "== 3. split-text -> $DATA/text"
rm -rf "$WORK/text"
"$PY" -m hojo_jp.data.merge split-text "$WORK/analysed.jsonl" --index "$WORK/input.jsonl" \
  --out-dir "$WORK/text"
mkdir -p "$DATA/text"
cp -f "$WORK"/text/*.jsonl "$DATA/text/"
echo "== 4. check"
"$PY" -m hojo_jp.data.merge check "$DATA"
echo "MECARI_DONE in $(( $(date +%s) - t0 )) s"
