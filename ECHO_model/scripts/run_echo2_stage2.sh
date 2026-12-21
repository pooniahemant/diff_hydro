#!/usr/bin/env bash
# Stage 2 (fixing B): round-1 single-change variants (3 seeds), blocked CV of B and B2 (3 folds x 2 seeds),
# and B2 on the official split (3 seeds).  See docs/echo2/EXPERIMENTS.md section 4.
# usage: scripts/run_echo2_stage2.sh round1 | cvB | cvBak | b2   (each phase launches in the background and waits)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/echo2/runs results/echo2/cv
launch () { OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup python -m echo2.train "configs/experiments/$1.yaml" --seed "$2" \
            > "results/echo2/runs/$1_s$2.log" 2>&1 & }
launch_cv () { OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup python -m echo2.train "configs/experiments/$1.yaml" --seed "$2" \
               --cv-fold "$3" > "results/echo2/cv/$1_f$3_s$2.log" 2>&1 & }
case "${1:-}" in
  round1) for s in 1 2 3; do for e in B_n1 B_gw1 B_ak B_int B_wp; do launch "$e" "$s"; done; done ;;
  cvB)    for f in 0 1 2; do for s in 1 2; do launch_cv B "$s" "$f"; done; done ;;
  cvBak)  for f in 0 1 2; do for s in 1 2; do launch_cv B_ak "$s" "$f"; done; done ;;
  b2)     # optional: B2 is the B_ak configuration under a new name; B_ak runs already hold its results
          for s in 1 2 3; do launch B2 "$s"; done
          for f in 0 1 2; do for s in 1 2; do launch_cv B2 "$s" "$f"; done; done ;;
  *) echo "usage: $0 round1|cvB|cvBak|b2"; exit 1 ;;
esac
wait
