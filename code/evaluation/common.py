"""Shared helpers for the evaluation scripts."""
import copy
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from obstacle.config import PROJECT_ROOT, load_config  # noqa: E402

OUT_DIR = PROJECT_ROOT / "outputs" / "ablation"
DEPTH_VARIANTS = ("dav2_vits", "dav2_vitb", "midas")
SEG_VARIANTS = ("mobile_sam", "sam2")


def variant_config(base: dict, depth: str = None, segmenter: str = None) -> dict:
    """Copy of the config set up for one depth model and/or one segmenter."""
    cfg = copy.deepcopy(base)
    if depth == "midas":
        cfg["depth"]["kind"] = "midas"
    elif depth in ("dav2_vits", "dav2_vitb"):
        cfg["depth"]["kind"] = "depth_anything_v2"
        cfg["depth"]["depth_anything_v2"]["encoder"] = depth.split("_")[1]
    elif depth is not None:
        raise ValueError(f"unknown depth variant {depth}")
    if segmenter is not None:
        if segmenter not in SEG_VARIANTS:
            raise ValueError(f"unknown segmenter {segmenter}")
        cfg["segmenter"]["enabled"] = True
        cfg["segmenter"]["kind"] = segmenter
    return cfg


def base_config() -> dict:
    return load_config()


def write_json(name: str, data) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
