#!/usr/bin/env bash
# Phase 4 replay（EXP-022）: 英語・中国語の replay データを 1 台（RTX 4090）で前処理する。
# 中身はソースごとに scripts/vast_jobs/p2_ingest_source.sh を順に呼ぶだけ（shard をワーカーに分け、
# $OUT/w<i>/ に出す。再実行で続きから）。手順と見積もり: docs/datasets/replay-en-zh.md
#
#   # 2 台案（台 A が英語、台 B が中国語）
#   python -m tools.vast run --session p4-en <idA> -- env SOURCES="emilia_yodas_en libritts_r_en" \
#     bash scripts/vast_jobs/p4_ingest_replay.sh
#   python -m tools.vast run --session p4-zh <idB> -- env SOURCES="aishell3_zh emilia_yodas_zh" \
#     bash scripts/vast_jobs/p4_ingest_replay.sh
#   # 4 台案（時間優先）: SOURCES に 1 つずつ渡す
#
# 環境変数
#   SOURCES     既定 "emilia_yodas_en libritts_r_en aishell3_zh emilia_yodas_zh"（configs/data/p4_<名前>.yaml）
#   OUT_ROOT    既定 /workspace/data/p4。各ソースは $OUT_ROOT/<名前>/（w<i>/、summary.json、logs/）
#   WORKERS     1 GPU を分けるプロセス数（既定 3。p2 と同じ）
#   CORPORA     既定 /workspace/data/corpora。AISHELL-3 の tgz と展開先（$CORPORA/aishell3）
#   AISHELL3_URLS  空白区切りの取得元（先頭から試す。既定は OpenSLR の本家・US・EU）
#   KEEP_TGZ    1 なら展開後も AISHELL-3 の tgz（19 GB）を消さない（既定 0）
#   PYTHON      既定 .venv/bin/python
#
# 後処理（merge・重複排除・声クラスタ・split）はしない。日本語の出力と一緒に
# python -m hojo_jp.data.merge で統合する（docs/datasets/replay-en-zh.md の 5 節）。
# 英中の行は Mecari を通さない（text_rendered と frontend_id を manifest に持つ）。
set -euo pipefail
SOURCES="${SOURCES:-emilia_yodas_en libritts_r_en aishell3_zh emilia_yodas_zh}"
OUT_ROOT="${OUT_ROOT:-/workspace/data/p4}"
WORKERS="${WORKERS:-3}"
CORPORA="${CORPORA:-/workspace/data/corpora}"
AISHELL3_URLS="${AISHELL3_URLS:-https://www.openslr.org/resources/93/data_aishell3.tgz https://us.openslr.org/resources/93/data_aishell3.tgz https://openslr.elda.org/resources/93/data_aishell3.tgz}"
KEEP_TGZ="${KEEP_TGZ:-0}"
PY="${PYTHON:-.venv/bin/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT_ROOT"

# 設定を先に全部確かめる（途中のソースで typo に気づかないように）
for name in $SOURCES; do
  cfg="configs/data/p4_${name}.yaml"
  [ -f "$cfg" ] || { echo "ERROR: $cfg が無い（SOURCES=$SOURCES）" >&2; exit 2; }
  "$PY" -c 'import sys; from hojo_jp.data.pipeline.config import load_config; load_config(sys.argv[1])' "$cfg"
done

# AISHELL-3: OpenSLR の tgz（19 GB、1 本）を取って展開する。HF の回数制限には当たらない。
fetch_aishell3() {
  local dest="$CORPORA/aishell3" tgz="$CORPORA/data_aishell3.tgz"
  if [ -f "$dest/.extracted" ]; then
    echo "aishell3: 展開済み（$dest）"
    return 0
  fi
  mkdir -p "$CORPORA" "$dest"
  if [ ! -s "$tgz" ]; then
    local t0 ok=0
    t0=$(date +%s)
    for url in $AISHELL3_URLS; do
      echo "aishell3: 取得 $url"
      if curl -L --fail --retry 5 --retry-delay 5 -C - -sS -o "$tgz.part" "$url"; then
        ok=1
        break
      fi
      echo "aishell3: 失敗（次の取得元を試す）"
    done
    [ "$ok" -eq 1 ] || { echo "ERROR: AISHELL-3 を取得できなかった" >&2; exit 1; }
    mv "$tgz.part" "$tgz"
    echo "aishell3: download_seconds=$(( $(date +%s) - t0 )) bytes=$(stat -c %s "$tgz" 2>/dev/null || wc -c <"$tgz")"
  fi
  local t1
  t1=$(date +%s)
  if command -v pigz >/dev/null 2>&1; then
    tar -I pigz -xf "$tgz" -C "$dest"
  else
    tar -xzf "$tgz" -C "$dest"
  fi
  echo "aishell3: extract_seconds=$(( $(date +%s) - t1 ))"
  # 書き起こしと wav の数を突き合わせる（tar の一部が黙って欠ける事故に備える）
  "$PY" - "$dest" <<'PYEOF'
import sys
from hojo_jp.data.sources.aishell3 import Aishell3Source
src = Aishell3Source(sys.argv[1])
entries = src.entries()
n = sum(len(v) for v in entries.values())
base = src._base()
wavs = sum(1 for _ in base.glob("*/wav/*/*.wav"))
print(f"aishell3: speakers={len(entries)} transcripts={n} wavs={wavs}")
if n == 0 or wavs < 0.95 * n:
    sys.exit("aishell3: wav が書き起こしより 5% 以上少ない（展開に失敗した可能性）")
PYEOF
  touch "$dest/.extracted"
  [ "$KEEP_TGZ" = "1" ] || rm -f "$tgz"
}

rc=0
for name in $SOURCES; do
  cfg="configs/data/p4_${name}.yaml"
  out="$OUT_ROOT/$name"
  echo "=== $name: config=$cfg out=$out workers=$WORKERS"
  case "$name" in
    aishell3_zh) fetch_aishell3 ;;
  esac
  t0=$(date +%s)
  if CONFIG="$cfg" OUT="$out" WORKERS="$WORKERS" PYTHON="$PY" bash "$HERE/p2_ingest_source.sh"; then
    echo "=== $name: done in $(( $(date +%s) - t0 )) s"
  else
    echo "=== $name: FAILED（$out/logs を見る。同じコマンドで続きから再開できる）" >&2
    rc=1
  fi
done

# ソースごとの採用時間を 1 つにまとめる（merge の前の目安）
"$PY" - "$OUT_ROOT" "$SOURCES" <<'PYEOF'
import json, sys
from pathlib import Path
root, names = Path(sys.argv[1]), sys.argv[2].split()
rows = {}
for name in names:
    p = root / name / "summary.json"
    if not p.is_file():
        rows[name] = {"missing": True}
        continue
    s = json.loads(p.read_text("utf-8"))
    rows[name] = {k: s.get(k) for k in ("input_hours", "accepted_hours", "accepted_hours_rate",
                                         "elapsed_seconds", "rx_bytes", "reject_reasons")}
(root / "replay_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", "utf-8")
for name, r in rows.items():
    print(name, json.dumps({k: v for k, v in r.items() if k != "reject_reasons"}, ensure_ascii=False))
PYEOF
exit "$rc"
