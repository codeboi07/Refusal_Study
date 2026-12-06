"""Compatibility entry point; run python -m evaluation.watch_gpu_capacity."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.watch_gpu_capacity import main

if __name__ == "__main__":
    sys.exit(main())
