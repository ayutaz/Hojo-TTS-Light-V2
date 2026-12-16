#!/usr/bin/env bash
# Phase 5 Stop-Aware GROW RL（H100 80GB 1 枚）。手順・既定値の理由: docs/training/rl.md
#   DATA_DIR=/workspace/data/p2/merged INIT=/workspace/runs/j1_prod/checkpoints/step-00120000.pt \
#     bash scripts/vast_jobs/p5_rl_grow.sh                                           # 本番
#   CONFIG=configs/rl/smoke.yaml RUN_NAME=rl_smoke DATA_DIR=... INIT=... bash ...   # smoke（20 step）
# checkpoint.resume は auto なので、止まったら同じコマンドで続きから再開する。
# 参照モデル（W2 の錨）は毎回 INIT から作り直すので、再開しても INIT を変えないこと。
#
# 環境変数:
#   DATA_DIR         必須。統合データ（latents/ speaker/ manifest/ text/ splits/）
#   INIT             必須。J1 の checkpoint（.pt / .safetensors）か、書き出したパッケージのディレクトリ
#   RUN_NAME         既定 rl_grow。出力は /workspace/runs/$RUN_NAME
#   CONFIG           既定 configs/rl/j1_grow.yaml（smoke は configs/rl/smoke.yaml）
#   REF_AUDIO        既定 /workspace/ref_ja_tsukuyomi.wav。評価フックの参照音声
#   MAX_STEPS        任意。run.max_steps を上書き（LR は constant なので曲線は変わらない）
#   BATCH            任意。data.batch_size（1 step のプロンプト数）を上書き
#   G                任意。loss.kwargs.rollout.group_size（1 プロンプトあたりの候補数）を上書き
#   ASR_BACKEND      auto（既定）| faster_whisper | hf_whisper。auto は CTranslate2 が GPU を
#                    見られなければ hf_whisper（openai/whisper-large-v3-turbo）に切り替える
#   EXTRA_OVERRIDES  任意。空白区切りの a.b=c（例: "loss.kwargs.reward.lambda_nostop=0"）
#   HOJO_TTS_HF_DIR  既定 /workspace/ckpt/Hojo-TTS-Light-V2（公開重み）
set -euo pipefail
: "${DATA_DIR:?DATA_DIR を指定する（統合データのディレクトリ）}"
: "${INIT:?INIT を指定する（J1 の checkpoint か書き出したパッケージ）}"
RUN_NAME="${RUN_NAME:-rl_grow}"
CONFIG="${CONFIG:-configs/rl/j1_grow.yaml}"
REF_AUDIO="${REF_AUDIO:-/workspace/ref_ja_tsukuyomi.wav}"
ASR_BACKEND="${ASR_BACKEND:-auto}"
OUT="/workspace/runs/$RUN_NAME"
mkdir -p "$OUT"

[ -d "$DATA_DIR/text" ] || { echo "ERROR: $DATA_DIR/text が無い（Mac で Mecari の解析を回して送る）" >&2; exit 2; }
for d in latents speaker; do
  [ -d "$DATA_DIR/$d" ] || { echo "ERROR: $DATA_DIR/$d が無い" >&2; exit 2; }
done
[ -f "$REF_AUDIO" ] || { echo "ERROR: 参照音声 $REF_AUDIO が無い（評価フックで使う）" >&2; exit 2; }
[ -f "$CONFIG" ] || { echo "ERROR: $CONFIG が無い" >&2; exit 2; }

OVERRIDES=(data.kwargs.data_dir="$DATA_DIR" run.output_dir="$OUT")
if [ -f "$INIT" ]; then
  OVERRIDES+=(model.kwargs.init="$INIT")
elif [ -d "$INIT" ] && [ -f "$INIT/config.json" ]; then
  # 書き出したパッケージ（拡張済みの tokenizer を含む）から直接作る
  OVERRIDES+=(model.kwargs.init=null model.kwargs.hf_dir="$INIT" model.kwargs.tokenizer_extension=false
              data.kwargs.hf_dir="$INIT" data.kwargs.tokenizer_extension=false)
else
  echo "ERROR: INIT=$INIT は checkpoint ファイルでも、config.json を持つパッケージでもない" >&2
  exit 2
fi

export HOJO_TTS_HF_DIR="${HOJO_TTS_HF_DIR:-/workspace/ckpt/Hojo-TTS-Light-V2}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# DataLoader のワーカーはテンソルをファイル記述子で渡す（p2_train_j1.sh と同じ対策）
ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 65536 2>/dev/null || true
echo "ulimit -n: $(ulimit -n)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# faster-whisper（CTranslate2）は pip の nvidia パッケージの cuDNN / cuBLAS を自分では探さない。
# torch と同じ venv に入っているものを LD_LIBRARY_PATH に足す。
NV_LIBS="$(.venv/bin/python - <<'PY'
import importlib.util
import os

dirs = []
for pkg in ("nvidia.cudnn", "nvidia.cublas"):
    try:
        spec = importlib.util.find_spec(pkg)
    except ModuleNotFoundError:
        spec = None
    if spec is None or not spec.submodule_search_locations:
        continue
    for base in spec.submodule_search_locations:
        lib = os.path.join(base, "lib")
        if os.path.isdir(lib):
            dirs.append(lib)
print(":".join(dirs))
PY
)"
if [ -n "$NV_LIBS" ]; then
  export LD_LIBRARY_PATH="${NV_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  echo "LD_LIBRARY_PATH += $NV_LIBS"
fi

HF_ASR=(loss.kwargs.asr.backend=hf_whisper loss.kwargs.asr.model=openai/whisper-large-v3-turbo)
case "$ASR_BACKEND" in
  auto)
    if .venv/bin/python -c "import sys, ctranslate2; sys.exit(0 if ctranslate2.get_cuda_device_count() > 0 else 1)" 2>/dev/null; then
      echo "reward ASR: faster_whisper（CTranslate2 が GPU を使える）"
    else
      echo "WARNING: CTranslate2 が GPU を使えない（import 失敗か GPU 0 台）。報酬の ASR を hf_whisper に切り替える（word timestamps 無し → t_end はエネルギーだけ）" >&2
      OVERRIDES+=("${HF_ASR[@]}")
    fi
    ;;
  faster_whisper) ;;
  hf_whisper) OVERRIDES+=("${HF_ASR[@]}") ;;
  *) echo "ERROR: ASR_BACKEND は auto | faster_whisper | hf_whisper" >&2; exit 2 ;;
esac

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

[ -n "${BATCH:-}" ] && OVERRIDES+=(data.batch_size="$BATCH")
[ -n "${MAX_STEPS:-}" ] && OVERRIDES+=(run.max_steps="$MAX_STEPS")
[ -n "${G:-}" ] && OVERRIDES+=(loss.kwargs.rollout.group_size="$G")
# shellcheck disable=SC2206  # 空白区切りの a.b=c を分ける
[ -n "${EXTRA_OVERRIDES:-}" ] && OVERRIDES+=(${EXTRA_OVERRIDES})

echo "run=$RUN_NAME config=$CONFIG init=$INIT data=$DATA_DIR asr=$ASR_BACKEND overrides=${OVERRIDES[*]}" | tee -a "$OUT/train.log"
set +e
.venv/bin/python -m hojo_jp.rl --config "$JOB_CONFIG" --override "${OVERRIDES[@]}" 2>&1 | tee -a "$OUT/train.log"
code=${PIPESTATUS[0]}
set -e
# 終了コード: 0 完走、3 発散、4 更新停止（update_guard）、75 SIGTERM で中断（同じコマンドで再開）
echo "exit=$code" | tee -a "$OUT/train.log"
exit "$code"
