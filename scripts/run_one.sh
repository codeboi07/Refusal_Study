#!/usr/bin/env bash
# One condition: train the adapter, then generate on the three evaluation sets.
# A finished step is skipped, so a stopped job can start again with no lost work.
#
# Usage: scripts/run_one.sh <method> <format> <seed> [safety_n]
set -euo pipefail

method=$1
format=$2
seed=$3
safety_n=${4:-0}

run="runs/${method}-${format}-s${seed}"
if [ "$safety_n" != "0" ]; then run="runs/safety${safety_n}-${method}-${format}-s${seed}"; fi

# Each model is evaluated on the base it was trained on.
base=full
if [ "$method" = "qlora" ]; then base=4bit; fi

if [ ! -f "$run/manifest.json" ]; then
  python -m fme.train --method "$method" --format "$format" --seed "$seed" --safety-n "$safety_n" --out "$run"
fi
if [ ! -f "$run/eval/generation_manifest.json" ]; then
  python -m fme.generate --base "$base" --adapter "$run/adapter" --out "$run/eval"
fi
