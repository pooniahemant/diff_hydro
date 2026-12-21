#!/usr/bin/env bash
# Stage 3: B2 on all 671 CAMELS basins, 3 seeds (EXPERIMENTS.md section 5). CPU, one thread per run.
# Outputs: results/echo2/runs671/B2_671_s<seed>/ ; then: python -m echo2.evaluate --runs results/echo2/runs671
#          --out results/echo2/eval671 --cache data_cache/camels671 && python -m echo2.figures671
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/echo2/runs671
for s in 1 2 3; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup python -m echo2.train configs/experiments/B2_671.yaml --seed "$s" \
    > "results/echo2/runs671/B2_671_s$s.log" 2>&1 &
done
wait
