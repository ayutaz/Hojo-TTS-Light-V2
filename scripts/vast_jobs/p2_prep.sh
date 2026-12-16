#!/usr/bin/env bash
# Phase 2 の各インスタンスで最初に 1 回だけ実行する準備。
#   公開パッケージ（VAE・ECAPA を含む）と、前処理で使うモデル（Silero・DNSMOS・kotoba-whisper）を取得し、
#   CUDA と回線の速さを確かめる。複数プロセスが同じモデルを同時に取得しないよう、ジョブの前に済ませる。
#   bash scripts/vast_jobs/p2_prep.sh
set -euo pipefail
PY="${PYTHON:-.venv/bin/python}"
MODEL_DIR="${HOJO_MODEL_DIR:-/workspace/ckpt/Hojo-TTS-Light-V2}"
CONFIG="${CONFIG:-configs/data/vast_bench_local.yaml}"
export PATH=/root/.local/bin:$PATH
[ -f /root/.hojo/secrets.env ] && set -a && . /root/.hojo/secrets.env && set +a

t0=$(date +%s)
.venv/bin/hf download HojoAI/Hojo-TTS-Light-V2 --local-dir "$MODEL_DIR" >/dev/null
echo "hojo_package_seconds=$(( $(date +%s) - t0 ))"

"$PY" - "$CONFIG" <<'PYEOF'
import sys
from hojo_jp.data.pipeline.config import load_config
from hojo_jp.data.pipeline.audio import ensure_silero_model
from hojo_jp.data.pipeline.quality import ensure_dnsmos_model
from huggingface_hub import snapshot_download
cfg, _ = load_config(sys.argv[1])
ensure_silero_model(cfg.stage_section("trim").get("model_dir"))
ensure_dnsmos_model(cfg.stage_section("quality").get("model_dir", "~/.cache/hojo_jp/models"))
snapshot_download(cfg.stage_section("asr").get("model_id", "kotoba-tech/kotoba-whisper-v2.0"))
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PYEOF

# 回線の実測（gol の tar 1 本の先頭 2GB を捨てながら読む）
t1=$(date +%s)
url="https://huggingface.co/datasets/midralab/gol-dataset/resolve/main/CF173750ADD32802E3258D5F350623BE.tar"
bytes=$(curl -sL -r 0-2147483647 -H "Authorization: Bearer ${HF_TOKEN:-}" "$url" -o /dev/null -w '%{size_download}')
dt=$(( $(date +%s) - t1 )); [ "$dt" -gt 0 ] || dt=1
echo "hf_download_MBps=$(( bytes / dt / 1000000 )) (bytes=$bytes seconds=$dt)"
nproc; free -g | head -2; df -h /workspace | tail -1
