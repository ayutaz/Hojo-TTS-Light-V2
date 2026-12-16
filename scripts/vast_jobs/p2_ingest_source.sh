#!/usr/bin/env bash
# Phase 2: 1 つのソース（moe、JA_Emilia_Yodas_266h、JVS、JSUT、CV など）を 1 台で取り込む汎用ジョブ。
#   python -m tools.vast run --session <名前> <id> -- env CONFIG=configs/data/p2_xxx.yaml \
#       OUT=/workspace/data/p2/xxx WORKERS=3 bash scripts/vast_jobs/p2_ingest_source.sh
#
# 環境変数
#   CONFIG     必須。パイプラインの設定（configs/data/p2_*.yaml）
#   OUT        出力先。省略時は設定の output_dir
#   WORKERS    1 GPU を分けるプロセス数（既定 3。RTX 4090 + 32 CPU の推奨値）
#   PYTHON     既定 .venv/bin/python
#   DOWNLOADS  任意の事前取得。空白区切りで URL=DEST（DEST があれば飛ばす）。
#              URL を gdrive:<id> にすると Google Drive から gdown で取る（JVS 用）。
#              例: DOWNLOADS="http://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip=/workspace/data/corpora/jsut_ver1.1.zip"
#
# 並列の仕方（p1_bench_local.sh との違い）
#   パイプラインの --num-workers は全ワーカーが同じソースを最初から全部読むので、HTTP や
#   ストリーミングのソースでは転送が WORKERS 倍になる。ここでは先にソースの shard
#   （moe のキャラクター、parquet のファイル、tar など）を round-robin でワーカーに分け、
#   各ワーカーを別の出力ディレクトリ $OUT/w<i>/ で --num-workers 1 として走らせる。
#   割り当ては $OUT/partition.json に保存し、再実行ではそれを使う（完了 shard は飛ばして再開）。
#   source.kind が source 以外（synthetic など）は分割せず 1 ワーカー。
#
# 出力
#   $OUT/w<i>/            ワーカーごとのデータセット（manifest/、latents/、speaker/、text/、records/、stats/summary.json）
#   $OUT/partition.json   shard の割り当て
#   $OUT/summary.json     全ワーカーの合計（入力・採用時間、採用率、落とした理由、実時間、受信バイト数）
#   $OUT/logs/            worker<i>.log、gpu.csv
#
# 後処理（重複排除・声クラスタ・split、--postprocess）はしない。
# 複数ソースの $OUT/w<i>/ をまとめた後に別の担当が行う。
set -euo pipefail
: "${CONFIG:?CONFIG=configs/data/p2_xxx.yaml を指定してください}"
WORKERS="${WORKERS:-3}"
PY="${PYTHON:-.venv/bin/python}"
DOWNLOADS="${DOWNLOADS:-}"
export PATH=/root/.local/bin:$PATH
# 断片化で確保量が膨らむのを抑える（CUDA を初期化する前に設定が要る）
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# HF_TOKEN など（値は表示しない）
# shellcheck disable=SC1091
if [ -f /root/.hojo/secrets.env ]; then set -a; . /root/.hojo/secrets.env; set +a; fi

if [ -z "${OUT:-}" ]; then
  OUT=$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["output_dir"])' "$CONFIG")
fi
mkdir -p "$OUT/logs"
echo "config=$CONFIG out=$OUT workers=$WORKERS"

# /proc/net/dev の lo 以外の受信バイト数の合計（Linux 以外は 0）
rx_bytes() {
  if [ -r /proc/net/dev ]; then
    awk 'NR > 2 { gsub(/:/, " "); if ($1 != "lo") s += $2 } END { printf "%.0f\n", s + 0 }' /proc/net/dev
  else
    echo 0
  fi
}

size_bytes() {
  if du -sb "$1" >/dev/null 2>&1; then du -sb "$1" | cut -f1; else echo $(( $(du -sk "$1" | cut -f1) * 1024 )); fi
}

# ---------------------------------------------------------------- 任意の事前取得
for item in $DOWNLOADS; do
  url="${item%%=*}"
  dest="${item#*=}"
  if [ -z "$url" ] || [ "$dest" = "$item" ]; then
    echo "DOWNLOADS の形が不正です（URL=DEST）: $item"; exit 1
  fi
  if [ -e "$dest" ]; then
    echo "download skip (exists): $dest"
    continue
  fi
  mkdir -p "$(dirname "$dest")"
  td=$(date +%s)
  case "$url" in
    gdrive:*)
      id="${url#gdrive:}"
      if "$PY" -c 'import gdown' 2>/dev/null; then
        "$PY" -m gdown --continue -O "$dest.part" "$id" || true
      elif command -v uvx >/dev/null 2>&1; then
        uvx gdown --continue -O "$dest.part" "$id" || true
      fi
      if [ ! -s "$dest.part" ]; then
        echo "Google Drive から取得できませんでした（id=$id）。手で $dest に置いてから再実行してください。"
        exit 1
      fi
      mv "$dest.part" "$dest"
      ;;
    *)
      curl -L --fail --retry 5 --retry-delay 5 -C - -sS -o "$dest.part" "$url"
      mv "$dest.part" "$dest"
      ;;
  esac
  echo "download_seconds=$(( $(date +%s) - td )) bytes=$(size_bytes "$dest") dest=$dest"
done

# ---------------------------------------------------------------- モデルの事前取得
# 複数プロセスが同じファイルを同時に書かないよう、起動前に 1 回だけ取得する
"$PY" - "$CONFIG" <<'PYEOF'
import sys
from hojo_jp.data.pipeline.config import load_config
from hojo_jp.data.pipeline.audio import ensure_silero_model
from hojo_jp.data.pipeline.quality import ensure_dnsmos_model
cfg, _ = load_config(sys.argv[1])
if cfg.stage_enabled("trim"):
    ensure_silero_model(cfg.stage_section("trim").get("model_dir"))
if cfg.stage_enabled("quality"):
    ensure_dnsmos_model(cfg.stage_section("quality").get("model_dir", "~/.cache/hojo_jp/models"))
asr = cfg.stage_section("asr")
if cfg.stage_enabled("asr"):
    from huggingface_hub import snapshot_download
    snapshot_download(asr.get("model_id", "kotoba-tech/kotoba-whisper-v2.0"))
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
PYEOF

# ---------------------------------------------------------------- shard の割り当て
# 最後の行に実際のワーカー数を出す
N=$("$PY" - "$CONFIG" "$OUT" "$WORKERS" <<'PYEOF'
import copy, importlib, json, sys
from pathlib import Path
import yaml

config_path, out, workers = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
raw = yaml.safe_load(open(config_path, encoding="utf-8"))
src = raw.get("source") or {}
part_path = out / "partition.json"
if part_path.exists():
    part = json.loads(part_path.read_text("utf-8"))
    print(f"reuse {part_path}", file=sys.stderr)
else:
    if src.get("kind") == "source":
        shards = src.get("shards")
        if not shards:
            module, _, attr = str(src["target"]).partition(":")
            obj = getattr(importlib.import_module(module), attr)(**dict(src.get("kwargs") or {}))
            shards = obj.list_shards()
            close = getattr(obj, "close", None)
            if callable(close):
                close()
        shards = [str(s) for s in shards]
        if not shards:
            sys.exit("source has no shards")
        n = max(1, min(workers, len(shards)))
        groups = [shards[i::n] for i in range(n)]
    else:
        n, groups = 1, [None]
    part = {"workers": n, "shards": groups, "config": config_path}
    out.mkdir(parents=True, exist_ok=True)
    part_path.write_text(json.dumps(part, ensure_ascii=False, indent=1) + "\n", "utf-8")
n = int(part["workers"])
for i, group in enumerate(part["shards"]):
    cfg = copy.deepcopy(raw)
    if group is not None:
        cfg.setdefault("source", {})["shards"] = list(group)
    cfg["output_dir"] = str(out / f"w{i}")
    cfg["name"] = f"{raw.get('name', 'dataset')}-w{i}"
    if raw.get("limit_hours") is not None:
        cfg["limit_hours"] = float(raw["limit_hours"]) / n
    wdir = out / f"w{i}"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), "utf-8"
    )
    count = "all" if group is None else len(group)
    print(f"worker {i}: {count} shards", file=sys.stderr)
print(n)
PYEOF
)
N=$(echo "$N" | tail -n 1)
FRACTION=$("$PY" -c "print(round(0.95 / $N, 3))")
echo "workers=$N cuda_memory_fraction=$FRACTION"

# ---------------------------------------------------------------- 起動
rx0=$(rx_bytes)
t1=$(date +%s)
pids=()
for i in $(seq 0 $((N - 1))); do
  "$PY" -m hojo_jp.data.pipeline --config "$OUT/w$i/config.yaml" --output-dir "$OUT/w$i" \
    --cuda-memory-fraction "$FRACTION" >"$OUT/logs/worker$i.log" 2>&1 &
  pids+=($!)
done
# GPU の使用率とメモリを 30 秒ごとに記録（ジョブ終了で止める。nvidia-smi が無ければ何もしない）
(while true; do
   nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >>"$OUT/logs/gpu.csv" 2>/dev/null || true
   sleep 30
 done) &
mon=$!
disown "$mon" 2>/dev/null || true
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill "$mon" 2>/dev/null || true
elapsed=$(( $(date +%s) - t1 ))
rx=$(( $(rx_bytes) - rx0 ))
for i in $(seq 0 $((N - 1))); do tail -n 3 "$OUT/logs/worker$i.log" || true; done
[ "$rc" -eq 0 ] || echo "a worker failed (see $OUT/logs); summarizing what finished"

# ---------------------------------------------------------------- 集計
for i in $(seq 0 $((N - 1))); do
  if [ ! -f "$OUT/w$i/stats/summary.json" ] || [ "$rc" -ne 0 ]; then
    "$PY" -m hojo_jp.data.pipeline --config "$OUT/w$i/config.yaml" --output-dir "$OUT/w$i" \
      --summary-only >/dev/null || true
  fi
done
"$PY" - "$OUT" "$N" "$elapsed" "$rx" "$CONFIG" <<'PYEOF'
import json, sys
from pathlib import Path

out, n, elapsed, rx, config = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
per, reasons = [], {}
tot = {"input_hours": 0.0, "accepted_hours": 0.0, "n_input": 0, "n_accepted": 0, "shards": 0}
for i in range(n):
    path = out / f"w{i}" / "stats" / "summary.json"
    if not path.exists():
        per.append({"worker": i, "missing": True})
        continue
    s = json.loads(path.read_text("utf-8"))
    for k in tot:
        tot[k] += s.get(k) or 0
    for st in s.get("stages", []):
        bucket = reasons.setdefault(st["stage"], {})
        for r, c in (st.get("reasons") or {}).items():
            bucket[r] = bucket.get(r, 0) + int(c)
    per.append({"worker": i, **{k: s.get(k) for k in (*tot, "wall_sec", "wall_sec_per_input_hour", "source_sec")}})
h = tot["input_hours"]
summary = {
    "config": config,
    "workers": n,
    "elapsed_seconds": elapsed,
    "rx_bytes": rx,
    **tot,
    "acceptance_rate": tot["n_accepted"] / tot["n_input"] if tot["n_input"] else None,
    "accepted_hours_rate": tot["accepted_hours"] / h if h else None,
    "machine_sec_per_input_hour": elapsed / h if h else None,
    "reject_reasons": {k: v for k, v in reasons.items() if v},
    "per_worker": per,
    "output_dirs": [str(out / f"w{i}") for i in range(n)],
}
(out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PYEOF
echo "out_bytes=$(size_bytes "$OUT")"
[ "$rc" -eq 0 ] || exit 1
