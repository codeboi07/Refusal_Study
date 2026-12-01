#!/usr/bin/env bash
# The main study: 3 methods x 3 formats for each seed given.
# The seed loop is the outer loop. If the budget ends early, the finished work is
# then a complete 3 x 3 grid for each finished seed, never a partial grid.
#
# Usage: scripts/run_matrix.sh 0 1 2
set -euo pipefail

for seed in "$@"; do
  for format in chatml alpaca plain; do
    for method in lora dora qlora; do
      echo "=== $(date -u +%FT%TZ) ${method} ${format} seed ${seed}"
      scripts/run_one.sh "$method" "$format" "$seed"
    done
  done
done
