"""Compatibility entry point for evaluation.run_utility."""

import sys
from evaluation import run_utility as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
