"""Compatibility entry point for evaluation.generate."""

import sys
from evaluation import generate as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
