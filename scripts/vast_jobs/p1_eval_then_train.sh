#!/usr/bin/env bash
# GPU を取り合わないよう、ベースライン評価 → J1 1,000 step を順に回す。
set -uo pipefail
bash scripts/vast_jobs/p1_baseline_eval.sh
rm -rf /workspace/runs/j1_smoke
bash scripts/vast_jobs/p1_train_final.sh
