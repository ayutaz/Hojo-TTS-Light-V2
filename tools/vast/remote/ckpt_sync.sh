#!/bin/bash
# チェックポイントを HF Hub の private repo へ定期退避する (Vast インスタンス上で実行)。
#
#   bash tools/vast/remote/ckpt_sync.sh [--once] [--dir checkpoints] [--repo USER/hojo-v2-ckpt]
#                                       [--revision exp012] [--interval-min 30] [--include '*.pt'] [--create]
#
# - repo は --repo か環境変数 HF_CKPT_REPO。トークンは環境変数 HF_TOKEN
#   (Vast のアカウント環境変数、または `setup --push-hf-token` が置く /root/.hojo/secrets.env)。
# - 上げる前に毎回 private であることを確かめ、public なら何も上げずに止まる (hf_private_upload.py)。
# - 常駐させるなら: python -m tools.vast run <ID> --session ckpt -- bash tools/vast/remote/ckpt_sync.sh --revision <exp>
# - ウォッチドッグは締め切り時に `--once` で最後の退避を試みる。
set -uo pipefail
set +x  # トークンを xtrace で出さない

[ -f /root/.hojo/env ] && . /root/.hojo/env
[ -f /root/.hojo/secrets.env ] && . /root/.hojo/secrets.env

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
REPO="${HF_CKPT_REPO:-}"
DIR="checkpoints"
INTERVAL="${HF_CKPT_INTERVAL_MIN:-30}"
ONCE=0
EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --once) ONCE=1 ;;
    --dir) DIR="$2"; shift ;;
    --repo) REPO="$2"; shift ;;
    --revision) EXTRA+=(--revision "$2"); shift ;;
    --interval-min) INTERVAL="$2"; shift ;;
    --include) EXTRA+=(--include "$2"); shift ;;
    --create) EXTRA+=(--create) ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

[ -n "$REPO" ] || { echo "repo 未指定 (--repo か HF_CKPT_REPO)" >&2; exit 2; }
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN 未設定" >&2; exit 4; }
export HF_TOKEN
cd "$REPO_ROOT"

upload_once() {
  [ -d "$DIR" ] || { echo "$(date -u +%FT%TZ) $DIR が無い (skip)"; return 0; }
  if [ -x .venv/bin/python ] && .venv/bin/python -c 'import huggingface_hub' 2>/dev/null; then
    .venv/bin/python "$HERE/hf_private_upload.py" --repo "$REPO" --folder "$DIR" "${EXTRA[@]}"
  else
    uv run --no-project --with huggingface_hub python "$HERE/hf_private_upload.py" --repo "$REPO" --folder "$DIR" "${EXTRA[@]}"
  fi
}

while :; do
  upload_once
  rc=$?
  echo "$(date -u +%FT%TZ) ckpt_sync rc=$rc"
  [ $rc -eq 3 ] && { echo "repo が private でないため停止しました" >&2; exit 3; }
  [ $ONCE -eq 1 ] && exit $rc
  sleep $((INTERVAL * 60))
done
