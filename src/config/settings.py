from __future__ import annotations

from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str = "config.yaml") -> dict:
    path = PROJECT_ROOT / config_path
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # convert important paths to absolute Path objects
    for key, rel_path in config["paths"].items():
        config["paths"][key] = PROJECT_ROOT / rel_path

    return config