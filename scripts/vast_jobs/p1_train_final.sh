#!/usr/bin/env bash
# EXP-003 本番: t サンプル 4・batch 16 で 1,000 step（計測で 18.4GB・83 発話/秒だった組み合わせ）。
set -euo pipefail
BATCHES=16 PROBE_STEPS=1 FINAL_BATCH=16 TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES=4 PROBE_ONLY=0 \
  bash scripts/vast_jobs/p1_train_smoke.sh
