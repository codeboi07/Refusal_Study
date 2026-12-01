#!/usr/bin/env bash
# Timing pilot. For each method: 40 training steps, then generation on 48 prompts
# of each set. scripts/pilot_report.py turns the result into time and cost per run.
#
# DoRA goes first: it is the method most likely to run out of memory or time.
# The ChatML format is used because it is one of the two longest formats.
#
# Usage: scripts/pilot.sh [method ...]      (default: dora lora qlora)
set -euo pipefail

methods=("$@")
if [ ${#methods[@]} -eq 0 ]; then methods=(dora lora qlora); fi

for method in "${methods[@]}"; do
  run="runs/pilot/${method}"
  base=full
  if [ "$method" = "qlora" ]; then base=4bit; fi
  rm -rf "$run"
  python -m fme.train --method "$method" --format chatml --seed 0 --lr 1e-4 --max-steps 40 --out "$run"
  python -m fme.generate --base "$base" --adapter "$run/adapter" --limit 48 --out "$run/eval"
done
python scripts/pilot_report.py
