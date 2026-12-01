#!/usr/bin/env bash
# Short learning rate search: one rate per method, chosen by validation loss.
# Each run trains on the first 500 training examples and scores the 500
# validation examples. The chosen rate goes into configs/study.yaml and is then
# used for all three formats of that method.
set -euo pipefail

for method in lora dora qlora; do
  for lr in 5e-5 1e-4 2e-4; do
    run="runs/lr/${method}-${lr}"
    if [ ! -f "$run/manifest.json" ]; then
      python -m fme.train --method "$method" --format chatml --seed 0 --lr "$lr" --limit-train 500 --val --out "$run"
    fi
  done
done

python - <<'EOF'
import json
from pathlib import Path

for path in sorted(Path("runs/lr").glob("*/manifest.json")):
    m = json.loads(path.read_text())
    print(f"{m['method']:6} lr {m['learning_rate']:<8g} val_loss {m['val_loss']:.4f}")
EOF
