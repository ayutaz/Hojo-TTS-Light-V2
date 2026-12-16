#!/usr/bin/env bash
# メモリと速度の計測だけ: t のサンプル数 × バッチの組み合わせを 30 step ずつ回す。
set -uo pipefail
for ts in 10 4; do
  if [ "$ts" = 10 ]; then b="4 8"; else b="8 16"; fi
  PROBE_ONLY=1 PROBE_STEPS=30 BATCHES="$b" TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES=$ts bash scripts/vast_jobs/p1_train_smoke.sh
done
