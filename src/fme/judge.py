"""Compatibility entry point for evaluation.judge."""

import sys
from evaluation import judge as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
