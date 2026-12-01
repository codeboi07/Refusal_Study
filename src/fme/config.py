from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "study.yaml"


def load(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)
