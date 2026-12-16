#!/usr/bin/env bash
# EXP-003: J1 の 1,000 step smoke（RTX 4090）。速度・VRAM・loss の推移と、パラメータが動いたかを測る。
#   DATA_DIR（既定 /workspace/data/bench-10h-local）は前処理の出力。text/ には Mecari の解析結果が要る
#   （Linux で pymecari が作れないため、Mac で python -m hojo_jp.text.batch を回して送る）。
set -euo pipefail
DATA_DIR="${DATA_DIR:-/workspace/data/bench-10h-local}"
BATCHES="${BATCHES:-16 24 32}"
PROBE_ONLY="${PROBE_ONLY:-0}"
PROBE_STEPS="${PROBE_STEPS:-60}"
# 公式の損失は 1 フレームにつき t を何個サンプルするか（上流の既定 10）。DiT のメモリはこれに比例する。
export TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES="${TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES:-10}"
echo "time_samples=$TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES batches=$BATCHES"
export HOJO_TTS_HF_DIR="${HOJO_TTS_HF_DIR:-/workspace/ckpt/Hojo-TTS-Light-V2}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# 1) バッチの大きさごとに 60 step だけ回して、速度とピークメモリを見る
[ "$PROBE_STEPS" -gt 1 ] && for b in $BATCHES; do
  .venv/bin/python -m hojo_jp.train --config configs/train/j1_smoke.yaml --override \
    data.kwargs.data_dir="$DATA_DIR" run.output_dir="/workspace/runs/j1_probe_ts${TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES}_b$b" \
    run.max_steps="$PROBE_STEPS" data.batch_size="$b" || echo "batch $b failed"
done
[ "$PROBE_ONLY" = 1 ] && exit 0
# 2) 本番の 1,000 step（バッチは FINAL_BATCH、既定 16）
.venv/bin/python -m hojo_jp.train --config configs/train/j1_smoke.yaml --override \
  data.kwargs.data_dir="$DATA_DIR" run.output_dir=/workspace/runs/j1_smoke data.batch_size="${FINAL_BATCH:-16}"
