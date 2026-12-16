#!/usr/bin/env bash
# gol の tar を丸ごと取得し、10 時間分の前処理ベンチと後処理（重複排除・話者クラスタ・split）を行う。
set -euo pipefail
TARS="${GOL_TARS:-CF173750ADD32802E3258D5F350623BE.tar 0E1867C0C44F9D3161898DB93EFEC2B8.tar}"
export PATH=/root/.local/bin:$PATH
[ -f /root/.hojo/secrets.env ] && set -a && . /root/.hojo/secrets.env && set +a
mkdir -p /workspace/data/gol-tars
t0=$(date +%s)
# shellcheck disable=SC2086
.venv/bin/hf download midralab/gol-dataset $TARS --repo-type dataset --local-dir /workspace/data/gol-tars >/dev/null
echo "download_seconds=$(( $(date +%s) - t0 )) bytes=$(du -sb /workspace/data/gol-tars | cut -f1)"
.venv/bin/python -m hojo_jp.data.pipeline --config configs/data/vast_bench_local.yaml
.venv/bin/python -m hojo_jp.data.pipeline --config configs/data/vast_bench_local.yaml --postprocess
cat /workspace/data/bench-10h-local/stats/summary.json
