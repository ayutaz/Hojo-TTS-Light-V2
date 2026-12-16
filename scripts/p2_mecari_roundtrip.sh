#!/usr/bin/env bash
# Phase 2: まとめた data_dir のテキストを Mac の Mecari で解析し、text/ をインスタンスに戻す（Mac で実行）。
# Linux では pymecari をビルドできない（clang 16+ が要る）ため。docs/datasets/merge.md。
#
#   bash scripts/p2_mecari_roundtrip.sh <instance_id> [<remote data_dir>]
#
#   1. インスタンスで export-text（解析に要る utterance_id・text_raw・shard だけの JSONL）
#   2. relay でその JSONL を Mac へ（$WORK/input.jsonl）
#   3. Mac で python -m hojo_jp.text.batch jsonl（D 案。中断しても同じコマンドで再開）
#   4. split-text で shard ごとの text/shard-XXXXX.jsonl に分ける
#   5. relay で text/ をインスタンスの <data_dir>/text に戻す（同名ファイルを上書き）
#   6. インスタンスで check（analysis の付いた行の数）
#
# 環境変数
#   WORK          Mac 側の作業場所（既定 data/p2/mecari/<instance_id>。data/ は git 管理外）。
#                 テキストは非公開データなので、ここ以外（/tmp など）には置かない。
#   STYLE         D（既定）/ C
#   READINGS      1（既定）で readings モデルも使う
#   WORKERS       解析のプロセス数（既定は CPU 数）
#   SKIP_EXPORT   1 ならインスタンスでの export-text を省く（p2_merge.sh が書いた input.jsonl を使う）
#   FRESH         1 なら前回の解析結果を消してやり直す（入力が変わったときは自動で消す）
#   PYMECARI_CACHE_DIR / PYMECARI_OFFLINE   Mecari のモデルの場所（docs/architecture/frontend.md）
set -euo pipefail
cd "$(dirname "$0")/.."
ID="${1:?usage: $0 <instance_id> [<remote data_dir>]}"
DATA="${2:-/workspace/data/p2/merged}"
PY="${PYTHON:-.venv/bin/python}"
WORK="${WORK:-data/p2/mecari/$ID}"
STYLE="${STYLE:-D}"
VAST=("$PY" -m tools.vast)

mkdir -p "$WORK/new"
chmod 700 "$WORK"
t0=$(date +%s)

if [ "${SKIP_EXPORT:-0}" != 1 ]; then
  echo "== 1. export-text on $ID"
  "${VAST[@]}" exec --timeout 1800 "$ID" -- \
    .venv/bin/python -m hojo_jp.data.merge export-text "$DATA" --out "$DATA/mecari/input.jsonl"
fi

echo "== 2. relay input.jsonl -> $WORK"
rm -f "$WORK/new/input.jsonl"
"${VAST[@]}" relay "$ID:$DATA/mecari/input.jsonl" "local:$WORK/new"
if [ "${FRESH:-0}" = 1 ] || ! cmp -s "$WORK/new/input.jsonl" "$WORK/input.jsonl"; then
  echo "   入力が新しいので前回の解析結果を消します"
  rm -f "$WORK/analysed.jsonl" "$WORK/analysed.jsonl.failures.jsonl" "$WORK/analysed.jsonl.summary.json"
fi
mv "$WORK/new/input.jsonl" "$WORK/input.jsonl"
wc -l "$WORK/input.jsonl"

echo "== 3. Mecari (style $STYLE)"
batch=(jsonl "$WORK/input.jsonl" "$WORK/analysed.jsonl" --id-field utterance_id
  --text-field text_raw --compare-field text_normalized --style "$STYLE")
[ "${READINGS:-1}" = 1 ] && batch+=(--readings)
[ -n "${WORKERS:-}" ] && batch+=(--workers "$WORKERS")
"$PY" -m hojo_jp.text.batch "${batch[@]}"

echo "== 4. split-text"
rm -rf "$WORK/text"
"$PY" -m hojo_jp.data.merge split-text "$WORK/analysed.jsonl" --index "$WORK/input.jsonl" \
  --out-dir "$WORK/text"

echo "== 5. relay text/ -> $ID:$DATA/text"
"${VAST[@]}" relay "local:$WORK/text" "$ID:$DATA"

echo "== 6. check on $ID"
"${VAST[@]}" exec --timeout 1800 "$ID" -- .venv/bin/python -m hojo_jp.data.merge check "$DATA"
echo "done in $(( $(date +%s) - t0 )) s (失敗の内訳: $WORK/analysed.jsonl.failures.jsonl)"
