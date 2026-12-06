"""Compatibility entry point for evaluation.evaluation."""

import sys
from evaluation import evaluation as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
