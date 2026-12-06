"""Compatibility entry point for evaluation.utility_generation."""

import sys
from evaluation import utility_generation as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
