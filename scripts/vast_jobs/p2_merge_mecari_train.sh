#!/usr/bin/env bash
# Phase 2 の仕上げを 1 台で続けて行う: 統合・後処理 → Mecari 解析（インスタンス上）→ J1 本番の学習。
#   python -m tools.vast run --session j1 <id> -- env PINS="fleurs_ja=test" bash scripts/vast_jobs/p2_merge_mecari_train.sh
# 環境変数: P2（既定 /workspace/data/p2）、DATA（既定 $P2/merged）、PINS、RUN_NAME（既定 j1_prod）、
#           SKIP_MERGE=1 / SKIP_MECARI=1 で各段を飛ばす。学習側の環境変数は p2_train_j1.sh と同じ。
set -euo pipefail
P2="${P2:-/workspace/data/p2}"
DATA="${DATA:-$P2/merged}"
if [ "${SKIP_MERGE:-0}" != 1 ]; then
  echo "== $(date -u +%FT%TZ) merge"
  P2="$P2" OUT="$DATA" PINS="${PINS:-}" bash scripts/vast_jobs/p2_merge.sh
fi
if [ "${SKIP_MECARI:-0}" != 1 ]; then
  echo "== $(date -u +%FT%TZ) mecari"
  DATA="$DATA" bash scripts/vast_jobs/p2_mecari_remote.sh
fi
echo "== $(date -u +%FT%TZ) train"
DATA_DIR="$DATA" RUN_NAME="${RUN_NAME:-j1_prod}" bash scripts/vast_jobs/p2_train_j1.sh
