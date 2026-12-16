#!/usr/bin/env bash
# Phase 2: gol-dataset を N 台で分けて取り込む（この台の担当ぶん）。
#   python -m tools.vast run --session p2gol0 <id> -- \
#       env MACHINE_INDEX=0 NUM_MACHINES=4 bash scripts/vast_jobs/p2_ingest_gol.sh
#
# 流れ
#   1. 計画: gol の metadata.tsv（固定したリビジョン）から、全台で同じ計画を作る（無ければ）。
#      話者は game_id/speaker で 0.5 h 以上、各 0.25 h で頭打ち（shuffle）、汎用名と
#      多数ゲームに出るハッシュは除外。選ばれる時間 / tar のバイト数が大きいゲームから、
#      選択時間が TARGET_INPUT_HOURS に届くまで取る。held-out のゲームは学習から外して記録。
#      台への割り当ては選択時間で均等（LPT）。計画は gol のメタデータ由来なので git に入れない。
#   2. 取得（裏で 1 プロセス）: 担当ゲームの tar を順に落とし、先読みは PREFETCH ゲームまで、
#      tar の合計は MAX_TAR_GB まで。落としたら索引を作って ready にする。全ワーカーが
#      終えたゲームの tar は消す。
#   3. 前処理（WORKERS 個のプロセスで 1 GPU を分ける）: 各プロセスはモデルを 1 回だけ読み、
#      ゲームごとに同じ出力先へ追記する（shard id はゲームごとの範囲。id % WORKERS で分担）。
#   4. 集計: stats/summary.json（段階ごとの採用率・速度）と stats/machine.json（ゲーム別・
#      取得失敗・突き合わせの警告）。後処理（重複排除・声クラスタ・split）はしない。
#
# 再開: 同じコマンドをもう一度実行する。終わった shard・ゲームは飛ばし、tar は落とし直す。
#
# 環境変数
#   MACHINE_INDEX, NUM_MACHINES   必須。台の番号（0 始まり）と台数
#   WORKERS            1 GPU のプロセス数（既定 3。RTX 4090 + 32 CPU の推奨）
#   OUT                出力先（既定 /workspace/data/p2/gol-m<MACHINE_INDEX>）
#   CONFIG             既定 configs/data/p2_gol.yaml
#   GOL_REVISION       gol-dataset の commit（既定は 2026-12-16 時点の main）
#   TARGET_INPUT_HOURS 全台の選択時間の合計（既定 590。採用率 69% で約 400 h）
#   MAX_HOURS_PER_SPEAKER  話者ごとの頭打ち（既定 0.25。0.5 にすると tar は 3.2 TB -> 1.2 TB、
#                      話者は 2,356 -> 1,179。docs/datasets/pipeline.md 第 11 節）
#   PLAN               計画ファイル（既定 /workspace/data/p2/gol-plan-N<台数>-cap<頭打ち>-t<目標>.json）
#   TAR_ROOT           tar の置き場（既定 /workspace/data/gol-tars-p2）
#   PREFETCH           処理中のほかに置いておくゲーム数の上限（取得中を含む。既定 3）
#   PARALLEL           同時に落とすゲーム数（既定 2）
#   MAX_TAR_GB         tar の合計の上限（計画のサイズで数える。既定 120）
#   MIN_FREE_GB        取得後に残す空き（既定 20）
#   STATUS_EVERY       進捗ログの間隔（秒、既定 60）
set -euo pipefail
: "${MACHINE_INDEX:?MACHINE_INDEX を指定してください（0 始まり）}"
: "${NUM_MACHINES:?NUM_MACHINES を指定してください}"
WORKERS="${WORKERS:-3}"
OUT="${OUT:-/workspace/data/p2/gol-m${MACHINE_INDEX}}"
CONFIG="${CONFIG:-configs/data/p2_gol.yaml}"
GOL_REVISION="${GOL_REVISION:-3548e28b35705caf2b9b8abd8f5b791ed040cfed}"
TARGET_INPUT_HOURS="${TARGET_INPUT_HOURS:-590}"
MAX_HOURS_PER_SPEAKER="${MAX_HOURS_PER_SPEAKER:-0.25}"
PLAN="${PLAN:-/workspace/data/p2/gol-plan-N${NUM_MACHINES}-cap${MAX_HOURS_PER_SPEAKER}-t${TARGET_INPUT_HOURS}.json}"
TAR_ROOT="${TAR_ROOT:-/workspace/data/gol-tars-p2}"
META_DIR="${META_DIR:-/workspace/data/gol-meta}"
PREFETCH="${PREFETCH:-3}"
PARALLEL="${PARALLEL:-2}"
MAX_TAR_GB="${MAX_TAR_GB:-120}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"
STATUS_EVERY="${STATUS_EVERY:-60}"
MODEL_DIR="${HOJO_MODEL_DIR:-/workspace/ckpt/Hojo-TTS-Light-V2}"
PY="${PYTHON:-.venv/bin/python}"
DRIVER=scripts/vast_jobs/p2_gol_ingest.py
export PATH=/root/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
[ -f /root/.hojo/secrets.env ] && set -a && . /root/.hojo/secrets.env && set +a
mkdir -p "$OUT/logs" "$TAR_ROOT" "$(dirname "$PLAN")"
COMMON=(--plan "$PLAN" --out "$OUT" --tar-root "$TAR_ROOT" --machine-index "$MACHINE_INDEX" --num-workers "$WORKERS")
echo "machine $MACHINE_INDEX/$NUM_MACHINES workers=$WORKERS out=$OUT"
[ -f "$OUT/logs/start_time" ] || date +%s >"$OUT/logs/start_time"

echo "== 1. 計画"
if [ ! -f "$PLAN" ]; then
  "$PY" "$DRIVER" plan --metadata "$META_DIR/metadata.tsv" --tar-sizes "$META_DIR/tar_sizes.json" \
    --revision "$GOL_REVISION" --out "$PLAN" --num-machines "$NUM_MACHINES" \
    --target-input-hours "$TARGET_INPUT_HOURS" --max-hours-per-speaker "$MAX_HOURS_PER_SPEAKER" \
    >"$OUT/logs/plan_report.json"
fi
"$PY" - "$PLAN" "$MACHINE_INDEX" <<'PYEOF'
import json, sys
plan = json.load(open(sys.argv[1])); m = plan["machines"][int(sys.argv[2])]
print(f"plan {plan['plan_id']}: {plan['totals']['games']} games, {plan['totals']['selected_hours']} h selected; "
      f"this machine: {len(m['games'])} games, {m['selected_hours']} h, {m['tar_gb']} GB of tars")
print("heldout:", " ".join(g["game_id"] for g in plan["heldout"]))
PYEOF

echo "== 2. モデル（1 回だけ取得）"
HF="$(dirname "$PY")/hf"; [ -x "$HF" ] || HF=hf
[ -f "$MODEL_DIR/config.json" ] || "$HF" download HojoAI/Hojo-TTS-Light-V2 --local-dir "$MODEL_DIR" >/dev/null
"$PY" - "$CONFIG" <<'PYEOF'
import sys
from hojo_jp.data.pipeline.config import load_config
from hojo_jp.data.pipeline.audio import ensure_silero_model
from hojo_jp.data.pipeline.quality import ensure_dnsmos_model
cfg, _ = load_config(sys.argv[1])
ensure_silero_model(cfg.stage_section("trim").get("model_dir"))
ensure_dnsmos_model(cfg.stage_section("quality").get("model_dir", "~/.cache/hojo_jp/models"))
if cfg.stage_enabled("asr"):
    from huggingface_hub import snapshot_download
    snapshot_download(cfg.stage_section("asr").get("model_id", "kotoba-tech/kotoba-whisper-v2.0"))
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PYEOF

echo "== 3. 取得と前処理"
"$PY" "$DRIVER" fetch "${COMMON[@]}" --prefetch "$PREFETCH" --parallel "$PARALLEL" --max-tar-gb "$MAX_TAR_GB" \
  --min-free-gb "$MIN_FREE_GB" >>"$OUT/logs/fetch.log" 2>&1 &
fetch_pid=$!
FRACTION=$(python3 -c "print(round(0.95 / $WORKERS, 3))")
pids=()
for k in $(seq 0 $((WORKERS - 1))); do
  "$PY" "$DRIVER" work "${COMMON[@]}" --config "$CONFIG" --worker-index "$k" \
    --cuda-memory-fraction "$FRACTION" --fetch-pid "$fetch_pid" >>"$OUT/logs/worker$k.log" 2>&1 &
  pids+=($!)
done
# GPU の使用率とメモリ（30 秒ごと）、進捗（STATUS_EVERY 秒ごと）
(while true; do
   nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >>"$OUT/logs/gpu.csv" 2>/dev/null || true
   sleep 30
 done) &
gpu_pid=$!
(while true; do
   sleep "$STATUS_EVERY"
   "$PY" "$DRIVER" status "${COMMON[@]}" 2>/dev/null | tee -a "$OUT/logs/progress.log" || true
   kill -0 "$fetch_pid" 2>/dev/null || echo "fetcher exited (see $OUT/logs/fetch.log)"
 done) &
status_pid=$!
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill "$gpu_pid" "$status_pid" 2>/dev/null || true
# 全ワーカーが終われば取得側も最後の tar を消して終わる。失敗時は止める。
if [ "$rc" -eq 0 ]; then
  for _ in $(seq 1 60); do kill -0 "$fetch_pid" 2>/dev/null || break; sleep 2; done
fi
kill "$fetch_pid" 2>/dev/null || true
wait "$fetch_pid" 2>/dev/null || true
tail -n 3 "$OUT"/logs/worker*.log
[ "$rc" -eq 0 ] || { echo "a worker failed (see $OUT/logs/worker*.log); 同じコマンドで再開できます"; exit 1; }

echo "== 4. 集計"
"$PY" "$DRIVER" finalize "${COMMON[@]}" --config "$CONFIG" | tee "$OUT/logs/final.log"
