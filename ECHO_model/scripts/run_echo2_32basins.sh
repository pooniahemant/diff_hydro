#!/usr/bin/env bash
# Full 32-basin training for ECHO v2 experiments (CPU, one thread per run, all runs in parallel).
# Main experiments: 3 seeds; ablations: 1 seed.  Outputs: results/echo2/runs/<name>_s<seed>/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/echo2/runs
launch () { OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup python -m echo2.train "configs/experiments/$1.yaml" --seed "$2" \
            > "results/echo2/runs/$1_s$2.log" 2>&1 & }
for s in 1 2 3; do for e in A B C C_pet D; do launch "$e" "$s"; done; done
for e in A_zero A_v2 B_smooth B_direct B_drift B_zero; do launch "$e" 1; done
# added after the first results (see EXPERIMENTS.md): D-term ablations and a strong drift penalty
for e in D_et D_tws B_drift_strong; do launch "$e" 1; done
wait
