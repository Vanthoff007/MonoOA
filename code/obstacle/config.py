"""Load and validate the YAML config."""
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "code" / "configs" / "default.yaml"
DEPTH_KINDS = ("depth_anything_v2", "midas")


class ConfigError(ValueError):
    """Raised when the config is missing a key or has a bad value."""


def resolve(path: str) -> Path:
    """Turn a config path (relative to the project root) into an absolute path."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    if not Path(path).is_file():
        raise ConfigError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate(cfg)
    return cfg


def validate(cfg: dict[str, Any]) -> None:
    for key in ("device", "third_party", "detector", "segmenter", "depth", "distance"):
        if key not in cfg:
            raise ConfigError(f"missing config section: {key}")
    if cfg["depth"].get("kind") not in DEPTH_KINDS:
        raise ConfigError(f"depth.kind must be one of {DEPTH_KINDS}")
    pct = cfg["distance"].get("percentile")
    if not isinstance(pct, (int, float)) or not 0 <= pct <= 100:
        raise ConfigError("distance.percentile must be between 0 and 100")
    shrink = cfg["distance"].get("box_shrink")
    if not isinstance(shrink, (int, float)) or not 0 <= shrink < 0.5:
        raise ConfigError("distance.box_shrink must be in [0, 0.5)")


def require_file(path: Path, what: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path
