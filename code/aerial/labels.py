"""Turn source labels into boxes (x, y, w, h in pixels, class name).

Pure functions on numpy arrays and text, so they are unit tested without any dataset.
"""
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    label: str

    def scaled(self, s: float) -> "Box":
        return Box(self.x * s, self.y * s, self.w * s, self.h * s, self.label)


def parse_visdrone(text: str, category_map: dict, skip_score_zero: bool = True,
                   max_truncation: int = 1) -> list:
    """Parse one VisDrone-DET annotation file.

    Each line: left, top, width, height, score, category, truncation, occlusion.
    Lines with a category not in `category_map` are dropped.
    """
    boxes = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip().rstrip(",")
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 8:
            raise ValueError(f"line {n}: expected 8 fields, got {len(parts)}")
        x, y, w, h, score, cat, trunc = (int(p) for p in parts[:7])
        label = category_map.get(cat)
        if label is None or (skip_score_zero and score == 0) or trunc > max_truncation:
            continue
        if w <= 0 or h <= 0:
            continue
        boxes.append(Box(x, y, w, h, label))
    return boxes


def read_class_dict(path: Path) -> dict:
    """Read a Semantic Drone class_dict.csv into {name: (r, g, b)}."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 4:
                continue
            try:
                rgb = tuple(int(v) for v in row[1:4])
            except ValueError:  # header row
                continue
            out[row[0].strip().lower()] = rgb
    if not out:
        raise ValueError(f"no classes read from {path}")
    return out


def mask_to_boxes(mask: np.ndarray, label: str, min_area_frac: float,
                  close_px: int = 0) -> list:
    """Split a binary mask into connected blobs and return one box per blob."""
    if mask.ndim != 2:
        raise ValueError("mask must be 2-D")
    m = mask.astype(np.uint8)
    if close_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = min_area_frac * mask.shape[0] * mask.shape[1]
    boxes = []
    for i in range(1, n):  # 0 is background
        x, y, w, h, area = stats[i]
        if area >= min_area:
            boxes.append(Box(float(x), float(y), float(w), float(h), label))
    return boxes


def semantic_rgb_to_boxes(label_rgb: np.ndarray, colours: dict, class_map: dict,
                          min_area_frac: float, close_px: int = 0) -> list:
    """Boxes for each mapped class in an RGB label image (H x W x 3, RGB order)."""
    if label_rgb.ndim != 3 or label_rgb.shape[2] != 3:
        raise ValueError("label image must be H x W x 3")
    boxes = []
    for src_name, dst in class_map.items():
        rgb = colours.get(src_name.lower())
        if rgb is None:
            raise KeyError(f"class '{src_name}' not in class_dict.csv")
        mask = np.all(label_rgb == np.array(rgb, dtype=label_rgb.dtype), axis=2)
        boxes += mask_to_boxes(mask, dst, min_area_frac, close_px)
    return boxes
