"""Compatibility entry point for evaluation.prepare_smoke."""

import sys
from evaluation import prepare_smoke as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
