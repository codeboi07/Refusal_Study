"""Compatibility entry point for evaluation.judge_sanity."""

import sys
from evaluation import judge_sanity as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
