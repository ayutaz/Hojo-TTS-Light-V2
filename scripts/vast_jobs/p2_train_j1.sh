#!/usr/bin/env bash
# J1 本番の学習（RTX 4090 24GB）。手順: docs/training/j1_prod.md
#   DATA_DIR=/workspace/data/j1 bash scripts/vast_jobs/p2_train_j1.sh                 # K=4 本番
#   K=10 CONFIG=configs/train/j1_prod_k10.yaml RUN_NAME=j1_k10 DATA_DIR=... bash ...  # K=10 比較
# checkpoint.resume は auto なので、止まったら同じコマンドで続きから再開する（cosine の長さは
# config の scheduler.total_steps で固定。MAX_STEPS だけ変えても LR の曲線は変わらない）。
#
# 環境変数:
#   DATA_DIR         必須。前処理の出力（latents/ speaker/ manifest/ text/ splits/）。text/ は Mac の Mecari 解析
#   RUN_NAME         既定 j1_prod。出力は /workspace/runs/$RUN_NAME
#   K                既定 4。TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES（1 フレームあたりの t のサンプル数）
#   CONFIG           既定 configs/train/j1_prod.yaml（K=10 なら configs/train/j1_prod_k10.yaml）
#   BATCH            任意。data.batch_size を上書き
#   MAX_STEPS        任意。run.max_steps を上書き
#   REF_AUDIO        既定 /workspace/ref_ja_tsukuyomi.wav。評価フックの参照音声
#   EXTRA_OVERRIDES  任意。空白区切りの a.b=c（例: "scheduler.total_steps=10000 scheduler.warmup_steps=300"）
set -euo pipefail
: "${DATA_DIR:?DATA_DIR を指定する（前処理の出力ディレクトリ）}"
RUN_NAME="${RUN_NAME:-j1_prod}"
K="${K:-4}"
CONFIG="${CONFIG:-configs/train/j1_prod.yaml}"
REF_AUDIO="${REF_AUDIO:-/workspace/ref_ja_tsukuyomi.wav}"
OUT="/workspace/runs/$RUN_NAME"
mkdir -p "$OUT"

if [ "$K" -ge 8 ] && [ "$CONFIG" = configs/train/j1_prod.yaml ] && [ -z "${BATCH:-}" ]; then
  echo "WARNING: K=$K で batch 16 はメモリ不足になる（EXP-003）。CONFIG=configs/train/j1_prod_k10.yaml か BATCH を指定する" >&2
fi
[ -d "$DATA_DIR/text" ] || { echo "ERROR: $DATA_DIR/text が無い（Mac で python -m hojo_jp.text.batch を回して送る）" >&2; exit 2; }
for d in latents speaker; do
  [ -d "$DATA_DIR/$d" ] || { echo "ERROR: $DATA_DIR/$d が無い" >&2; exit 2; }
done
[ -f "$REF_AUDIO" ] || { echo "ERROR: 参照音声 $REF_AUDIO が無い（評価フックで使う）" >&2; exit 2; }

export TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES="$K"
export HOJO_TTS_HF_DIR="${HOJO_TTS_HF_DIR:-/workspace/ckpt/Hojo-TTS-Light-V2}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# DataLoader のワーカーはテンソルをファイル記述子で渡す。既定の上限（1024）では
# 「OSError: [Errno 24] Too many open files」で止まった（2026-12-16、H100・43 万発話）
ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 65536 2>/dev/null || true
echo "ulimit -n: $(ulimit -n)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# eval.hooks はリストなので --override では要素を指せない。config を読み、評価フックの
# reference_audio を書き換えたものを $OUT/job_config.yaml に置いて、それを使う。
JOB_CONFIG="$OUT/job_config.yaml"
.venv/bin/python - "$CONFIG" "$JOB_CONFIG" "$REF_AUDIO" <<'PY'
import sys

import yaml

src, dst, ref = sys.argv[1:4]
with open(src, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
for hook in (cfg.get("eval") or {}).get("hooks") or []:
    kwargs = hook.setdefault("kwargs", {})
    if "reference_audio" in kwargs:
        kwargs["reference_audio"] = ref
with open(dst, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
PY

OVERRIDES=(data.kwargs.data_dir="$DATA_DIR" run.output_dir="$OUT")
[ -n "${BATCH:-}" ] && OVERRIDES+=(data.batch_size="$BATCH")
[ -n "${MAX_STEPS:-}" ] && OVERRIDES+=(run.max_steps="$MAX_STEPS")
# shellcheck disable=SC2206  # 空白区切りの a.b=c を分ける
[ -n "${EXTRA_OVERRIDES:-}" ] && OVERRIDES+=(${EXTRA_OVERRIDES})

echo "run=$RUN_NAME K=$K config=$CONFIG data=$DATA_DIR overrides=${OVERRIDES[*]}" | tee -a "$OUT/train.log"
set +e
.venv/bin/python -m hojo_jp.train --config "$JOB_CONFIG" --override "${OVERRIDES[@]}" 2>&1 | tee -a "$OUT/train.log"
code=${PIPESTATUS[0]}
set -e
# 終了コード: 0 完走、3 発散、4 更新停止（update_guard）、75 SIGTERM で中断（同じコマンドで再開）
echo "exit=$code" | tee -a "$OUT/train.log"
exit "$code"
