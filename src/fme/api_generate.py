"""Compatibility entry point for evaluation.api_generate."""

import sys
from evaluation import api_generate as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
