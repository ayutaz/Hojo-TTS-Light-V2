#!/usr/bin/env bash
# gol の tar を丸ごと取得し、10 時間分の前処理ベンチと後処理（重複排除・話者クラスタ・split）を行う。
#   bash scripts/vast_jobs/p1_bench_local.sh                 # 1 台で 3 プロセス（既定）
#   WORKERS=1 bash scripts/vast_jobs/p1_bench_local.sh       # 1 プロセス
#   CONFIG=configs/data/xxx.yaml OUT=/workspace/data/xxx WORKERS=2 bash ...
# 1 GPU を WORKERS 個のプロセスで分ける。各プロセスは
#   - CPU スレッド: cgroup の CPU 数 // WORKERS（runtime.num_threads: auto）
#   - GPU メモリ: 0.95 / WORKERS を上限（--cuda-memory-fraction。超えると VAE はバッチを半分にする）
# 出力: elapsed_seconds（全ワーカーの実時間）と、それを入力時間で割った machine_sec_per_input_hour。
# stats/summary.json の wall_sec はプロセスごとの時間の合計（1 台の実時間ではない）。
set -euo pipefail
TARS="${GOL_TARS:-CF173750ADD32802E3258D5F350623BE.tar 0E1867C0C44F9D3161898DB93EFEC2B8.tar}"
CONFIG="${CONFIG:-configs/data/vast_bench_local.yaml}"
OUT="${OUT:-/workspace/data/bench-10h-local}"
WORKERS="${WORKERS:-3}"
PY="${PYTHON:-.venv/bin/python}"
export PATH=/root/.local/bin:$PATH
# 断片化で確保量が膨らむのを抑える（CUDA を初期化する前に設定が要る）
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
[ -f /root/.hojo/secrets.env ] && set -a && . /root/.hojo/secrets.env && set +a
mkdir -p /workspace/data/gol-tars "$OUT/logs"
t0=$(date +%s)
# shellcheck disable=SC2086
.venv/bin/hf download midralab/gol-dataset $TARS --repo-type dataset --local-dir /workspace/data/gol-tars >/dev/null
echo "download_seconds=$(( $(date +%s) - t0 )) bytes=$(du -sb /workspace/data/gol-tars | cut -f1)"

# モデルを先に 1 回だけ取得する（複数プロセスが同じファイルを同時に書かないように）
"$PY" - "$CONFIG" <<'PYEOF'
import sys
from hojo_jp.data.pipeline.config import load_config
from hojo_jp.data.pipeline.audio import ensure_silero_model
from hojo_jp.data.pipeline.quality import ensure_dnsmos_model
cfg, _ = load_config(sys.argv[1])
ensure_silero_model(cfg.stage_section("trim").get("model_dir"))
ensure_dnsmos_model(cfg.stage_section("quality").get("model_dir", "~/.cache/hojo_jp/models"))
asr = cfg.stage_section("asr")
if cfg.stage_enabled("asr"):
    from huggingface_hub import snapshot_download
    snapshot_download(asr.get("model_id", "kotoba-tech/kotoba-whisper-v2.0"))
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PYEOF

FRACTION=$(python3 -c "print(round(0.95 / $WORKERS, 3))")
t1=$(date +%s)
pids=()
for i in $(seq 0 $((WORKERS - 1))); do
  "$PY" -m hojo_jp.data.pipeline --config "$CONFIG" --output-dir "$OUT" \
    --num-workers "$WORKERS" --worker-index "$i" --cuda-memory-fraction "$FRACTION" \
    >"$OUT/logs/worker$i.log" 2>&1 &
  pids+=($!)
done
# GPU の使用率とメモリを 30 秒ごとに記録（ジョブ終了で止める）
(while true; do
   nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >>"$OUT/logs/gpu.csv" 2>/dev/null || true
   sleep 30
 done) &
mon=$!
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill "$mon" 2>/dev/null || true
elapsed=$(( $(date +%s) - t1 ))
tail -n 3 "$OUT"/logs/worker*.log
[ "$rc" -eq 0 ] || { echo "a worker failed (see $OUT/logs)"; exit 1; }

"$PY" -m hojo_jp.data.pipeline --config "$CONFIG" --output-dir "$OUT" --summary-only
"$PY" - "$OUT" "$elapsed" "$WORKERS" <<'PYEOF'
import json, sys
out, elapsed, workers = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
s = json.load(open(f"{out}/stats/summary.json"))
h = s["input_hours"]
print(json.dumps({"workers": workers, "elapsed_seconds": elapsed, "input_hours": h,
                  "machine_sec_per_input_hour": elapsed / h if h else None,
                  "hours_for_1000h_on_one_machine": elapsed / h * 1000 / 3600 if h else None}))
PYEOF
"$PY" -m hojo_jp.data.pipeline --config "$CONFIG" --output-dir "$OUT" --postprocess
cat "$OUT/stats/summary.json"
