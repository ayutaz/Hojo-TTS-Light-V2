#!/usr/bin/env bash
# Phase 2: スタジオ朗読（JVS → JSUT）を 1 台で順に取り込む。JSUT は SNR の基準を直したので出力を作り直す。
#   python -m tools.vast run --session p2-corpora <id> -- bash scripts/vast_jobs/p2_ingest_corpora.sh
set -euo pipefail
JOB=scripts/vast_jobs/p2_ingest_source.sh
CONFIG=configs/data/p2_jvs.yaml OUT=/workspace/data/p2/jvs WORKERS=3 \
  DOWNLOADS="gdrive:19oAw8wWn3Y7z6CKChRdAyGOB9yupL_Xt=/workspace/data/corpora/jvs_ver1.zip" bash "$JOB"
rm -rf /workspace/data/p2/jsut
CONFIG=configs/data/p2_jsut.yaml OUT=/workspace/data/p2/jsut WORKERS=3 \
  DOWNLOADS="http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip=/workspace/data/corpora/jsut_ver1.1.zip" bash "$JOB"
echo "CORPORA_DONE"
