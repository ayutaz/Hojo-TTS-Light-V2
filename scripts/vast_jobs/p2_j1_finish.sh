#!/usr/bin/env bash
# J1 の学習が終わったあとの処理（学習と同じインスタンスで回す）
#   1. 最後の checkpoint を残しておく（keep_last で消えないように別の場所へ複製）
#   2. 公開パッケージと同じ形式に書き出す（CUDA 用の重み + ONNX を作り直す）
#   3. 120 文評価を、分割なし・40 字で分割の 2 通りで回す
#
#   RUN=/workspace/runs/j1_prod bash scripts/vast_jobs/p2_j1_finish.sh
# 手順: docs/training/j1_prod.md、docs/deployment/export.md、docs/evaluation/chunked-synthesis.md
set -euo pipefail

RUN="${RUN:-/workspace/runs/j1_prod}"
# BASE_PKG: 学習しない部分（config・tokenizer・VAE・凍結スカラー）を取る土台。p2_prep.sh の拡張パッケージが無い台では、
# 同じ拡張 tokenizer の書き出し（例: /workspace/export/j1_prod_step120000）でよい（J2 で使用）。
BASE_PKG="${BASE_PKG:-/root/.cache/hojo_jp/packages/hojo-v2-92d903c8-kana-related-s0}"
EXPORT_ROOT="${EXPORT_ROOT:-/workspace/export}"
export HOJO_TTS_HF_DIR="${HOJO_TTS_HF_DIR:-/workspace/ckpt/Hojo-TTS-Light-V2}"
PY=.venv/bin/python

CKPT="${CKPT:-$(ls "$RUN"/checkpoints/step-*.pt | sort | tail -1)}"
STEP="$(basename "$CKPT" .pt | sed 's/^step-0*//')"
NAME="$(basename "$RUN")_step${STEP}"
echo "== finish: run=$RUN checkpoint=$CKPT step=$STEP"

mkdir -p "$RUN/final"
KEEP="$RUN/final/$(basename "$CKPT")"
[ -f "$KEEP" ] || cp "$CKPT" "$KEEP"

echo "== $(date -u +%FT%TZ) export -> $EXPORT_ROOT/$NAME"
if [ -f "$EXPORT_ROOT/$NAME/hojo_jp_export.json" ]; then
  echo "already exported"
else
  mkdir -p "$EXPORT_ROOT"
  CUDA_VISIBLE_DEVICES= $PY -m hojo_jp.export package --trusted-checkpoint --allow-missing \
    --state "$KEEP" --base "$BASE_PKG" --out "$EXPORT_ROOT/$NAME" --onnx export \
    --meta "step=$STEP" --meta "run=$(basename "$RUN")"
fi

echo "== $(date -u +%FT%TZ) eval (no chunk / chunk 40)"
$PY scripts/eval_checkpoint_chunking.py --checkpoint "$KEEP" --chunk-max-chars 0 40 \
  --out "$RUN/final/eval_step${STEP}"
cat "$RUN/final/eval_step${STEP}/summary.md"
echo "FINISH_DONE $NAME"
