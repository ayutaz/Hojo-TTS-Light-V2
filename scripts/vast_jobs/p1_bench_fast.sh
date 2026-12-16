#!/usr/bin/env bash
# EXP-002b: GPU 化した前処理の実測。CUDA でのテスト → 3 プロセス → 1 プロセス（比較）。
set -uo pipefail
.venv/bin/python -m pytest tests/data/pipeline -q -p no:warnings 2>&1 | tail -3
OUT=/workspace/data/bench-fast-w3 WORKERS=3 bash scripts/vast_jobs/p1_bench_local.sh
OUT=/workspace/data/bench-fast-w1 WORKERS=1 bash scripts/vast_jobs/p1_bench_local.sh
