#!/usr/bin/env bash
# J2（英中の replay）: J1 の統合済みデータと英中の前処理の出力を 1 つに統合し、J1 の書き出しから学習する。
# 手順: docs/datasets/replay-en-zh.md 4 節
#
#   bash scripts/vast_jobs/p4_j2_train.sh
#
# 環境変数:
#   J1_MERGED  既定 /workspace/data/p2/merged（J1 の統合済み。Mecari の往復済み）
#   P4_DIR     既定 /workspace/data/p4。この下にある英中の出力（emilia_yodas_en・libritts_r_en・
#              aishell3_zh・emilia_yodas_zh）のうち、summary.json があるものだけを入れる
#   OUT        既定 /workspace/data/j2
#   RUN_NAME   既定 j2_replay
#   CONFIG     既定 configs/train/j2_replay.yaml
# 統合が済んでいれば（$OUT/manifest.json がある）統合を飛ばして学習だけを再開する。
set -euo pipefail
cd "$(dirname "$0")/../.."

J1_MERGED="${J1_MERGED:-/workspace/data/p2/merged}"
P4_DIR="${P4_DIR:-/workspace/data/p4}"
OUT="${OUT:-/workspace/data/j2}"
RUN_NAME="${RUN_NAME:-j2_replay}"
CONFIG="${CONFIG:-configs/train/j2_replay.yaml}"
PY=.venv/bin/python

if [ ! -f "$OUT/manifest.json" ]; then
  inputs=(--input "$J1_MERGED")
  for s in emilia_yodas_en libritts_r_en aishell3_zh emilia_yodas_zh; do
    if [ -f "$P4_DIR/$s/summary.json" ]; then
      inputs+=(--input "$P4_DIR/$s")
      echo "入力: $s"
    else
      echo "飛ばす（前処理の出力が無い）: $s"
    fi
  done
  $PY -m hojo_jp.data.merge merge "$OUT" "${inputs[@]}"
  $PY -m hojo_jp.data.merge postprocess "$OUT"
fi
$PY -m hojo_jp.data.merge check "$OUT"

K="${K:-4}" CONFIG="$CONFIG" RUN_NAME="$RUN_NAME" DATA_DIR="$OUT" \
  bash scripts/vast_jobs/p2_train_j1.sh
