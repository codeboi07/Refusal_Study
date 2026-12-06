"""Compatibility entry point for evaluation.analyze."""

import sys
from evaluation import analyze as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
