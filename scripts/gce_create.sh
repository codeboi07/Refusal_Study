#!/usr/bin/env bash
# Create the one GPU VM of the study. Run on the laptop, never on the VM.
# The VM costs about $0.85 per hour while it runs, and only the disk while stopped.
#
# Usage: scripts/gce_create.sh [zone] [max_run]
#   zone     default us-central1-a; try -b or -c if a zone is full
#   max_run  default 36h; the VM stops by itself after this time
set -euo pipefail

ZONE=${1:-us-central1-a}
MAX_RUN=${2:-36h}

# --configuration=fme        : the Columbia account and the course project, never the work account.
# g2-standard-8              : one L4 with 32 GB RAM. The RAM keeps the 15 GB model file in the
#                              page cache, so each run loads the model in about a minute.
#                              The 16 GB of g2-standard-4 would force a slow disk read every run.
# common-cu129 / Ubuntu 24.04: NVIDIA driver preinstalled, and Python 3.12 as on the laptop.
# --max-run-duration         : spend cap. The VM stops by itself, even if a job hangs.
# --no-address               : the Columbia organization forbids public IPs on VMs. SSH goes
#                              through IAP, and downloads go out through the NAT gateway
#                              fme-nat on router fme-router (created once, us-central1).
gcloud compute instances create fme-l4 \
  --configuration=fme \
  --zone="$ZONE" \
  --no-address \
  --machine-type=g2-standard-8 \
  --maintenance-policy=TERMINATE \
  --image-family=common-cu129-ubuntu-2404-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --boot-disk-type=pd-balanced \
  --max-run-duration="$MAX_RUN" \
  --instance-termination-action=STOP
