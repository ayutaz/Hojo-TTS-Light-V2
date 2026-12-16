#!/usr/bin/env bash
# J1 最終評価のうち、Mac の CPU（公式 onnx/infer.py）で「速さ（RTF と初回音声）」を測る。
#
# H100 側の最終評価の結果ディレクトリを Mac に取ってきた後で、リポジトリ直下から回す:
#
#   RESULTS=~/hojo_results/j1_final \
#   J1_PKG=~/hojo_pkgs/j1 \
#   REF=~/hojo_refs/tsukuyomi_VOICEACTRESS100_001_24k_mono.wav \
#   bash scripts/j1_final_eval_mac.sh
#
# 環境変数:
#   RESULTS       必須。H100 の最終評価の結果ディレクトリ（Mac 上）。ここの mac/ 以下に書く。
#   J1_PKG        必須。J1 の書き出しパッケージ（公式形式。onnx/ を含む）。
#   REF           必須。参照音声。EXP-000 と同じつくよみちゃん VOICEACTRESS100_001 の 24 kHz mono。
#   PUB_PKG       公開重み（既定: HF キャッシュの HojoAI/Hojo-TTS-Light-V2 snapshot 5a9774bb…）。
#   BASE_PKG      任意。学習前 + 拡張 tokenizer のパッケージ。あれば同じ文で測る（system=base_ext）。
#   PER_CATEGORY  既定 2（6 カテゴリ × 2 = 12 文）。
#   PY            既定 .venv/bin/python。
#   OMP_NUM_THREADS 既定 4（onnx/infer.py の既定と同じ。ORT intra-op も同じ数になる）。
#
# 測るもの（1 文 1 プロセス。CLI が同じ文で warm-up してから本番を 1 回測る）:
#   - J1:      data/eval/hojo_ja_cat_v1_D.json の synth_text（D 案）の 12 文
#   - public:  同じ 12 文（公開重みは D 案を読めないが、速さの比較になる）
#   - base_ext: 同じ 12 文（BASE_PKG があるときだけ）
#   - 上の各 system で EXP-000 の英語 1 文（id en2）
# 出力（H100 側の speed_cuda/<system>/<texts>/ と同じ並び。集計は texts ごとに分けて読む）:
#   $RESULTS/mac/speed_onnx/<system>/ja_D/  日本語 12 文（rows.jsonl, summary.json, audio/, logs/）
#   $RESULTS/mac/speed_onnx/<system>/en/    英語 1 文（日本語の統計に混ぜないため別にする）
#   system 名は j1 / public / base_ext。途中で止まっても、同じ指定で再実行すれば続きから測る。
# 最後に `python -m hojo_jp.eval.final summarize "$RESULTS"` で集計する（無ければ警告だけ）。
#
# 注意:
#   - 他の重い処理（学習、ASR、別の推論、大きなダウンロードなど）が同時に走っていると計時が
#     狂う（EXP-000 で、メモリ圧迫とスワップのせいで ONNX 以外の RTF が当てにならなかった）。
#     Activity Monitor でほかに重いものが無いことを確かめてから回す。
#   - 音声は RESULTS の下に置く。git には入れない（リポジトリの外に置くこと）。
#   - 所要時間の見積もり: 1 文あたりモデル読み込みと warm-up 込みで約 10〜25 秒（M4 Max、公開重み
#     の英語 1 文で実測 10 秒）。(12 + 1) 文 × system 数。J1 + public で 26 回 ≈ 5〜11 分、
#     base_ext も入れて 39 回 ≈ 7〜16 分。
#     long カテゴリの文は長いので、これより延びることがある。
set -euo pipefail

cd "$(dirname "$0")/.."

: "${RESULTS:?RESULTS（H100 の結果ディレクトリを Mac に置いた場所）を指定してください}"
: "${J1_PKG:?J1_PKG（J1 の書き出しパッケージ）を指定してください}"
: "${REF:?REF（参照音声 24 kHz mono）を指定してください}"
PUB_PKG="${PUB_PKG:-$HOME/.cache/huggingface/hub/models--HojoAI--Hojo-TTS-Light-V2/snapshots/5a9774bb89cbcadddb37b85b3ce5b0c111aa2eb3}"
BASE_PKG="${BASE_PKG:-}"
PER_CATEGORY="${PER_CATEGORY:-2}"
PY="${PY:-.venv/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

EVAL_SET="data/eval/hojo_ja_cat_v1_D.json"
EN_TEXT="Lions hunt their prey with sprints, whereas wolves take advantage of their stamina."

warn() { echo "[j1_final_eval_mac] WARNING: $*" >&2; }
info() { echo "[j1_final_eval_mac] $*"; }

[ -d "$RESULTS" ] || { echo "RESULTS not found: $RESULTS" >&2; exit 1; }
[ -f "$REF" ] || { echo "REF not found: $REF" >&2; exit 1; }
[ -x "$PY" ] || { echo "python not found: $PY" >&2; exit 1; }

# bench <system> <pkg>: 日本語 12 文と英語 1 文を測る。失敗した文があっても次へ進む。
bench() {
  local system="$1" pkg="$2"
  if [ ! -d "$pkg/onnx" ]; then
    warn "$system: $pkg/onnx が無いので飛ばす"
    return 0
  fi
  info "$system: 日本語 ${PER_CATEGORY}×6 文 ($pkg)"
  "$PY" -m hojo_jp.eval.official_bench --script onnx \
    --hf-model "$pkg" --system-name "$system" --reference-audio "$REF" \
    --out "$RESULTS/mac/speed_onnx/$system/ja_D" --texts-label ja_D \
    --texts-from "$EVAL_SET" --per-category "$PER_CATEGORY" --field synth_text \
    || warn "$system: 日本語の測定で失敗した文がある（rows.jsonl の error を見る）"
  info "$system: 英語 1 文 (en2)"
  "$PY" -m hojo_jp.eval.official_bench --script onnx \
    --hf-model "$pkg" --system-name "$system" --reference-audio "$REF" \
    --out "$RESULTS/mac/speed_onnx/$system/en" --texts-label en \
    --text "en2=$EN_TEXT" \
    || warn "$system: 英語の測定に失敗した（rows.jsonl の error を見る）"
}

mkdir -p "$RESULTS/mac"
started=$(date +%s)

[ -d "$J1_PKG/onnx" ] || { echo "J1_PKG に onnx/ がありません: $J1_PKG" >&2; exit 1; }
bench j1 "$J1_PKG"

if [ -d "$PUB_PKG" ]; then
  bench public "$PUB_PKG"
else
  warn "公開重みが見つからない（PUB_PKG=$PUB_PKG）。public は飛ばす"
fi

if [ -n "$BASE_PKG" ]; then
  bench base_ext "$BASE_PKG"
fi

info "測定の所要: $(( $(date +%s) - started )) 秒"

if "$PY" -c "import hojo_jp.eval.final" 2>/dev/null; then
  "$PY" -m hojo_jp.eval.final summarize "$RESULTS"
else
  warn "hojo_jp.eval.final が無いので集計は飛ばす（後で: $PY -m hojo_jp.eval.final summarize \"$RESULTS\"）"
fi
