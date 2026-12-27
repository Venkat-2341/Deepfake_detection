"""Project paths and config loading."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DFF_IMAGES = ROOT / "data" / "raw" / "dff" / "images"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"


def load_config(name):
    with open(ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)
