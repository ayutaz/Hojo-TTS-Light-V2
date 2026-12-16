#!/usr/bin/env bash
# Phase 2: JSUT（SNR の基準を直したので作り直す）→ CV → FLEURS（評価用）を 1 台で順に取り込む。
# JVS は JVS_GDRIVE_ID があるとき、または /workspace/data/corpora/jvs_ver1.zip を手で置いたときだけ。
# （2026-12-16、Google Drive の「ダウンロード数が多すぎる」で gdown が失敗した）
#   python -m tools.vast run --session p2-corpora <id> -- bash scripts/vast_jobs/p2_ingest_corpora.sh
set -uo pipefail
JOB=scripts/vast_jobs/p2_ingest_source.sh
fail=()
run() {  # run <name> [DOWNLOADS]
  echo "== $(date -u +%FT%TZ) start $1"
  if CONFIG="configs/data/p2_$1.yaml" OUT="/workspace/data/p2/$1" WORKERS=3 DOWNLOADS="${2:-}" bash "$JOB"; then
    echo "== $(date -u +%FT%TZ) done $1"
  else
    echo "== $(date -u +%FT%TZ) FAILED $1"; fail+=("$1")
  fi
}
rm -rf /workspace/data/p2/jsut
run jsut "http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip=/workspace/data/corpora/jsut_ver1.1.zip"
run cv_ja
run fleurs_ja_eval
if [ -n "${JVS_GDRIVE_ID:-}" ]; then
  run jvs "gdrive:${JVS_GDRIVE_ID}=/workspace/data/corpora/jvs_ver1.zip"
elif [ -f /workspace/data/corpora/jvs_ver1.zip ]; then
  run jvs
fi
[ ${#fail[@]} -eq 0 ] || { echo "failed: ${fail[*]}"; exit 1; }
echo "CORPORA_DONE"
