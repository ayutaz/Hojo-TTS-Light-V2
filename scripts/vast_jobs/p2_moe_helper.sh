#!/usr/bin/env bash
# moe の応援の台で動かす: 前のジョブを待つ → （gol の台なら）取得に失敗したゲームを取り直す → moe の割り当てを取り込む。
#   env WAIT_SESSIONS="p2gol0" GOL_INDEX=0 GOL_MACHINES=6 OUT=/workspace/data/p2/moe-h0 \
#       bash scripts/vast_jobs/p2_moe_helper.sh
# OUT/partition.json は scripts/p2_moe_rebalance.py が先に置く。
set -uo pipefail
for s in ${WAIT_SESSIONS:-}; do
  while tmux has-session -t "$s" 2>/dev/null; do sleep 20; done
  echo "== $(date -u +%FT%TZ) session $s finished"
done
if [ -n "${GOL_INDEX:-}" ]; then
  echo "== $(date -u +%FT%TZ) gol retry (machine $GOL_INDEX)"
  # p2_ingest_gol.sh も OUT を出力先として読むので、moe の OUT を渡さない（2026-12-16 にこれで
  # gol の全ゲームを moe-h<k> へ処理し直してしまった）
  env -u OUT -u CONFIG MACHINE_INDEX="$GOL_INDEX" NUM_MACHINES="${GOL_MACHINES:-6}" \
    bash scripts/vast_jobs/p2_ingest_gol.sh \
    || echo "== gol retry failed (rc=$?)"
fi
echo "== $(date -u +%FT%TZ) moe -> $OUT"
CONFIG="${CONFIG:-configs/data/p2_moe_plus.yaml}" OUT="$OUT" WORKERS="${WORKERS:-3}" \
  bash scripts/vast_jobs/p2_ingest_source.sh
