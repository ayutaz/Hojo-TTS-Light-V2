#!/usr/bin/env bash
# Phase 2: 小さいソース（JSUT → CV → FLEURS 評価用 → JVS）を 1 台で順に取り込む。
#   python -m tools.vast run --session p2-small <id> -- bash scripts/vast_jobs/p2_ingest_small.sh
# JVS は Google Drive の id が分かったときだけ（JVS_GDRIVE_ID）。1 つが失敗しても次へ進み、最後に失敗を報告する。
set -uo pipefail
JOB=scripts/vast_jobs/p2_ingest_source.sh
fail=()
run() {  # run <name> [DOWNLOADS]
  local name="$1" dl="${2:-}"
  echo "== $(date -u +%FT%TZ) start $name"
  if CONFIG="configs/data/p2_${name}.yaml" OUT="/workspace/data/p2/${name}" WORKERS="${WORKERS:-3}" \
      DOWNLOADS="$dl" bash "$JOB"; then
    echo "== $(date -u +%FT%TZ) done $name"
  else
    echo "== $(date -u +%FT%TZ) FAILED $name"; fail+=("$name")
  fi
}
run jsut "http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip=/workspace/data/corpora/jsut_ver1.1.zip"
run cv_ja
run fleurs_ja_eval
if [ -n "${JVS_GDRIVE_ID:-}" ]; then
  run jvs "gdrive:${JVS_GDRIVE_ID}=/workspace/data/corpora/jvs_ver1.zip"
fi
[ ${#fail[@]} -eq 0 ] || { echo "failed: ${fail[*]}"; exit 1; }
echo "ALL_SMALL_DONE"
