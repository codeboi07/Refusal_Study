"""Compatibility entry point for evaluation.judge_validation."""

import sys
from evaluation import judge_validation as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
