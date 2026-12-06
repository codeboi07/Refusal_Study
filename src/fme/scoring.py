"""Compatibility entry point for evaluation.scoring."""

import sys
from evaluation import scoring as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
