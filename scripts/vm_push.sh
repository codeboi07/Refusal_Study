#!/usr/bin/env bash
# Copy the code and the prepared data from the laptop to the VM.
# Runs, results, and the VM's own venv are never touched.
#
# Usage: scripts/vm_push.sh [zone]
set -euo pipefail

ZONE=${1:-europe-west3-a}
FLAGS=(--zone "$ZONE" --tunnel-through-iap --configuration=fme --quiet)

cd "$(dirname "$0")/.."
# .env holds the API key. It stays on the laptop: the judge runs here, not on the VM.
tar --exclude=./.env --exclude=./.venv --exclude=./runs --exclude=./results --exclude=./.remember \
    --exclude='*.docx' --exclude='__pycache__' --exclude='*.egg-info' --exclude=./.pytest_cache \
    -czf /tmp/fme.tgz .
gcloud compute scp /tmp/fme.tgz fme-l4:fme.tgz "${FLAGS[@]}" > /dev/null
gcloud compute ssh fme-l4 "${FLAGS[@]}" \
  --command "mkdir -p fme && tar -xzf fme.tgz -C fme && sed -i 's/\r\$//' fme/scripts/*.sh && echo pushed" < /dev/null
