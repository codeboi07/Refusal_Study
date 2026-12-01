#!/usr/bin/env bash
# One-time setup on the GPU VM. Run from the project folder.
set -euo pipefail

python3 -m venv .venv || { sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv && python3 -m venv .venv; }
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements-gpu.txt
pip install --quiet --no-deps -e .

# Download the pinned base model once. Later loads read it from the local cache.
python - <<'EOF'
from huggingface_hub import snapshot_download
from fme import config

cfg = config.load()
print(snapshot_download(cfg["model"]["id"], revision=cfg["model"]["revision"]))
EOF

# The same tests as on the laptop. They must pass here before any GPU hour is spent.
python -m pytest -q
nvidia-smi --query-gpu=name,memory.total --format=csv
