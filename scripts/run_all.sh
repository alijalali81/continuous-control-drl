#!/usr/bin/env bash
# Reproduce the committed multi-seed benchmark (results.json, RESULTS.md, plots).
set -euo pipefail

cd "$(dirname "$0")/.."

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

python3 scripts/benchmark.py \
  --envs pendulum planarreacher \
  --algos sac sac_simba td3 td3_simba crossq \
  --seeds 0 1 2 \
  --steps 12000 \
  --warmup-steps 1000 \
  --eval-every 2000 \
  --eval-episodes 5 \
  --hidden 64 \
  --critic-hidden 64 \
  --baseline-episodes 20 \
  --workers "${WORKERS:-8}" \
  --out-dir benchmarks \
  --overwrite "$@"
