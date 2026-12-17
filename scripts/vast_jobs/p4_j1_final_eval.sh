#!/usr/bin/env bash
# J1 の最終評価一式（H100 側）。p2_j1_finish.sh が書き出したパッケージを評価する。
#   速さ（公式 infer.py）→ 読み CER（120 文、40 字分割・分割なし）→ 未学習話者 zero-shot
#   （FLEURS ja test・gol held-out。CER と SIM）→ 英語・中国語の維持（学習前の公開重みと比較）
# 結果は $OUT に jsonl と summary.md でまとめる。Mac 側の ONNX の速さは scripts/j1_final_eval_mac.sh。
#
#   python -m tools.vast run --session j1final <id> -- bash scripts/vast_jobs/p4_j1_final_eval.sh
#   # 動作確認（各項目 3 件まで）
#   python -m tools.vast run --session j1final <id> -- env LIMIT=3 OUT=/workspace/eval/j1_final_smoke \
#     bash scripts/vast_jobs/p4_j1_final_eval.sh
#
# 環境変数
#   PKG        J1 の書き出しパッケージ（既定 /workspace/export/j1_prod_step120000）
#   BASE_PKG   学習前（公開重み + 拡張 tokenizer）のパッケージ（既定は p2_j1_finish.sh と同じ）
#   PUB_PKG    学習前の公開重み（既定 /workspace/ckpt/Hojo-TTS-Light-V2）
#   DATA_DIR   学習データ（merge の出力。既定 /workspace/data/p2/merged）
#   REF        共通の参照音声（既定 /workspace/ref_ja_tsukuyomi.wav。学習中の評価と同じ）
#   OUT        結果ディレクトリ（既定 /workspace/eval/j1_final_<PKG の名前>）
#   CONFIG     既定 configs/eval/suites/j1_final.yaml
#   ONLY       回す項目（空白かカンマ区切り。ssh 越しはカンマ。speed_cuda reading zeroshot_fleurs zeroshot_gol en_zh）
#   SYSTEMS    回す system（空白かカンマ区切り。j1 base_ext public）
#   LIMIT      各項目の件数の上限（動作確認用）
#   FORCE      1 なら終わった項目も回し直す（既定は done.json のある項目を飛ばす = 再開）
#   SIM_UNISPEECH_DIR / SIM_WAVLM_ECAPA_CKPT
#              Seed-TTS-eval と同じ WavLM-large + ECAPA の SIM も出すときだけ（無ければ飛ばす）
#   INSTALL_ZHCONV  1 なら zhconv を venv に入れる（中国語の繁体字を簡体字に揃える。pyproject には無い）
#   PYTHON     既定 .venv/bin/python
#
# 所要時間の目安（H100、未計測）: 速さ 15〜20 分（1 文 1 プロセスで読み込み込み約 20 秒 × 45 回）、
# 読み CER 5 分、zero-shot の評価セット作成 3〜5 分（manifest の読み込みと VAE 復元）、
# zero-shot 2 セット × (gt + 2 system) 15〜25 分、英中 5 分、初回のモデル取得（whisper-large-v3
# 約 3GB、wavlm-base-plus-sv 約 0.4GB）。合計 約 45〜60 分。
#
# 生成した音声と zero-shot の参照音声（gol・FLEURS の VAE 再構成）は $OUT の下に置く。
# 外部に公開しない。git に入れない。
set -euo pipefail
cd "$(dirname "$0")/../.."

PY="${PYTHON:-.venv/bin/python}"
export PKG="${PKG:-/workspace/export/j1_prod_step120000}"
export BASE_PKG="${BASE_PKG:-/root/.cache/hojo_jp/packages/hojo-v2-92d903c8-kana-related-s0}"
export PUB_PKG="${PUB_PKG:-/workspace/ckpt/Hojo-TTS-Light-V2}"
export DATA_DIR="${DATA_DIR:-/workspace/data/p2/merged}"
export REF="${REF:-/workspace/ref_ja_tsukuyomi.wav}"
export SIM_UNISPEECH_DIR="${SIM_UNISPEECH_DIR:-}"
export SIM_WAVLM_ECAPA_CKPT="${SIM_WAVLM_ECAPA_CKPT:-}"
CONFIG="${CONFIG:-configs/eval/suites/j1_final.yaml}"
OUT="${OUT:-/workspace/eval/j1_final_$(basename "$PKG")}"

echo "== $(date -u +%FT%TZ) J1 final eval -> $OUT"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv || true

missing=0
for pkg in "$PKG" "$BASE_PKG" "$PUB_PKG"; do
  for f in config.json tokenizer cuda/llm/model.safetensors cuda/dit/model.safetensors; do
    if [ ! -e "$pkg/$f" ]; then echo "missing: $pkg/$f" >&2; missing=1; fi
  done
done
for d in "$DATA_DIR/manifest" "$DATA_DIR/text" "$DATA_DIR/splits" "$DATA_DIR/latents"; do
  [ -d "$d" ] || { echo "missing: $d" >&2; missing=1; }
done
[ -f "$REF" ] || { echo "missing: $REF" >&2; missing=1; }
[ -f data/eval/hojo_ja_cat_v1_D.json ] || { echo "missing: data/eval/hojo_ja_cat_v1_D.json" >&2; missing=1; }
[ "$missing" = 0 ] || exit 2

# j1_dn（参照の雑音除去、EXP-009）は noisereduce を使う。pyproject の eval extra にあるが、
# このジョブは uv sync をしないので、古い venv では足りないときだけ入れる。
if ! "$PY" -c "import noisereduce" 2>/dev/null; then
  uv pip install --python "$PY" noisereduce==3.0.3
fi

if [ "${INSTALL_ZHCONV:-0}" = 1 ] && ! "$PY" -c "import zhconv" 2>/dev/null; then
  uv pip install --python "$PY" zhconv
fi
"$PY" -c "import zhconv" 2>/dev/null || echo "note: zhconv が無いので中国語の繁体字・簡体字は揃えない（比較は同じ ASR なので対応ありの差は読める）"

args=(--config "$CONFIG" --out "$OUT")
[ -n "${ONLY:-}" ] && args+=(--only ${ONLY//,/ })
[ -n "${SYSTEMS:-}" ] && args+=(--systems ${SYSTEMS//,/ })
[ -n "${LIMIT:-}" ] && args+=(--limit "$LIMIT")
[ "${FORCE:-0}" = 1 ] && args+=(--force)

mkdir -p "$OUT"
chmod 700 "$OUT"
rc=0
"$PY" -m hojo_jp.eval.final run "${args[@]}" 2>&1 | tee -a "$OUT/run.log" || rc=$?
echo "== $(date -u +%FT%TZ) done rc=$rc"
du -sh "$OUT" 2>/dev/null || true
echo "J1_FINAL_EVAL_DONE $OUT rc=$rc"
exit "$rc"
