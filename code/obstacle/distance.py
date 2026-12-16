"""Turn a depth map plus an object region into one distance value. Pure numpy."""
from typing import Optional

import numpy as np


def inner_box_mask(shape: tuple[int, int], box_xyxy, shrink: float) -> np.ndarray:
    """Boolean mask of the box, trimmed by `shrink` of its width/height on each side."""
    h, w = shape
    x1, y1, x2, y2 = box_xyxy
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    c1, r1 = int(np.clip(np.floor(x1 + dx), 0, w)), int(np.clip(np.floor(y1 + dy), 0, h))
    c2, r2 = int(np.clip(np.ceil(x2 - dx), 0, w)), int(np.clip(np.ceil(y2 - dy), 0, h))
    mask = np.zeros((h, w), dtype=bool)
    mask[r1:r2, c1:c2] = True
    return mask


def object_distance(
    depth: np.ndarray,
    region: np.ndarray,
    kind: str,
    percentile: float,
    min_pixels: int,
) -> Optional[float]:
    """Nearest-surface estimate of one object.

    For metric depth (smaller = closer) this is the `percentile`-th value inside the region.
    For inverse relative depth (larger = closer) it is the (100 - percentile)-th value,
    so both pick the near side of the object. Returns None if too few valid pixels.
    """
    if depth.shape != region.shape:
        raise ValueError(f"depth {depth.shape} and region {region.shape} differ in shape")
    values = depth[region.astype(bool)]
    values = values[np.isfinite(values)]
    if kind == "metric":
        values = values[values > 0]
        q = percentile
    elif kind == "inverse_relative":
        q = 100.0 - percentile
    else:
        raise ValueError(f"unknown depth kind: {kind}")
    if values.size < min_pixels:
        return None
    return float(np.percentile(values, q))
