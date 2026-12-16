#!/usr/bin/env bash
# Phase 2: 前処理の出力をまとめて 1 つの学習用 data_dir にし、後処理（重複排除・声クラスタ・split）と
# Mecari 用のテキスト書き出しまで行う。全ての出力が同じインスタンスの $P2 の下にある前提
# （他の台の出力は先に `python -m tools.vast relay` で持ってくる。docs/datasets/merge.md）。
#
#   python -m tools.vast run --session p2merge <id> -- bash scripts/vast_jobs/p2_merge.sh
#
# 環境変数
#   P2         入力の親（既定 /workspace/data/p2）
#   OUT        まとめた data_dir（既定 $P2/merged）
#   INPUTS     入力の指定を空白区切りで（[SOURCE=]DIR）。省略時は $P2 の下の各ディレクトリ
#              （merged と mecari を除く）。gol-m* は source を gol に揃える。それ以外は行の dataset_id。
#              ディレクトリが w0/ w1/ ... を持つ場合（p2_ingest_source.sh の出力）は自動で展開する。
#   LINK       auto（既定。ハードリンク、別ファイルシステムならシンボリックリンク）/ hardlink / symlink / copy
#   FORCE      1 なら既存の $OUT を作り直す（text/ も消えるので Mecari の往復をやり直す）
#   RATIOS     例 train=0.98,val=0.01,test=0.01（既定は merge.DEFAULT_POSTPROCESS）
#   PINS       例 "jsut=test jvs=test gol:game_id=G1,G2=test"（split を固定するもの）
#   SETTINGS   後処理の設定ファイル（YAML/JSON）。指定すると既定値の代わりに使う
#   PYTHON     既定 .venv/bin/python
set -euo pipefail
PY="${PYTHON:-.venv/bin/python}"
P2="${P2:-/workspace/data/p2}"
OUT="${OUT:-$P2/merged}"

if [ -z "${INPUTS:-}" ]; then
  INPUTS=""
  for d in "$P2"/*/; do
    d="${d%/}"
    name="$(basename "$d")"
    case "$name" in
      merged | mecari | "$(basename "$OUT")") continue ;;
      gol-m*) INPUTS="$INPUTS gol=$d" ;;
      *) INPUTS="$INPUTS $d" ;;
    esac
  done
fi
[ -n "${INPUTS// /}" ] || { echo "入力がありません: $P2" >&2; exit 2; }

args=()
for spec in $INPUTS; do args+=(--input "$spec"); done
[ "${FORCE:-0}" = 1 ] && args+=(--force)

echo "== merge -> $OUT"
"$PY" -m hojo_jp.data.merge merge "$OUT" --link "${LINK:-auto}" "${args[@]}"

pp=()
[ -n "${SETTINGS:-}" ] && pp+=(--settings "$SETTINGS")
[ -n "${RATIOS:-}" ] && pp+=(--ratios "$RATIOS")
for pin in ${PINS:-}; do pp+=(--pin "$pin"); done
echo "== postprocess"
"$PY" -m hojo_jp.data.merge postprocess "$OUT" "${pp[@]}"

echo "== export-text (Mecari の入力。Mac で scripts/p2_mecari_roundtrip.sh を実行する)"
"$PY" -m hojo_jp.data.merge export-text "$OUT" --out "$OUT/mecari/input.jsonl"
chmod -R go-rwx "$OUT/mecari"

echo "== check"
"$PY" -m hojo_jp.data.merge check "$OUT"
du -sh "$OUT" 2>/dev/null || true
