"""Turn relative depth (MiDaS) into metres with the flight height as the ruler.

MiDaS gives inverse depth up to an unknown scale and shift. For a camera at a known height over
flat ground, the true inverse depth of every ground pixel is known from its image row, so a
straight line  inverse_depth = a * midas + b  is fitted to the lower part of the image (RANSAC,
then least squares). The same known plane tells which pixels are ground.

Assumes fairly flat ground and no roll; the camera may look down by a known pitch. The height
must be above the ground in view; a barometer only gives height above take-off and drifts. If the
fit fails the caller gets None and must treat it as "no depth", never as "clear". Pure numpy;
code/rb5/ has the same maths in C++.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class HeightConfig:
    hfov_deg: float = 90.0          # camera horizontal field of view
    min_height_m: float = 1.0       # outside this range the height is refused (no depth)
    max_height_m: float = 10.0
    max_pitch_deg: float = 30.0     # a camera tilted more than this is refused (no depth)
    sample_from_row: float = 0.6    # fit on rows below this fraction of the image height
    sample_rows: int = 20           # sample grid of the fit
    sample_cols: int = 48
    iterations: int = 80
    inlier_frac: float = 0.05       # relative error of inverse depth that counts as ground
    min_inlier_frac: float = 0.3    # fewer inliers than this -> no ground found
    max_depth_m: float = 80.0       # farther (or beyond the horizon) is clipped to this
    obstacle_height_m: float = 0.5  # pixels higher than this above the ground are obstacles

    @classmethod
    def from_dict(cls, d: dict) -> "HeightConfig":
        cfg = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        if not 10.0 <= cfg.hfov_deg < 180.0:
            raise ValueError("hfov_deg must be between 10 and 180")
        if not 0 < cfg.min_height_m < cfg.max_height_m:
            raise ValueError("need 0 < min_height_m < max_height_m")
        if not 0.5 < cfg.sample_from_row < 1.0:
            raise ValueError("sample_from_row must be between 0.5 (the horizon) and 1")
        return cfg


def row_slopes(rows: np.ndarray, h: int, frame_hw: tuple, hfov_deg: float,
               pitch_down_deg: float = 0.0) -> np.ndarray:
    """Metres the ray through each depth-map row drops per metre of depth (forward distance along
    the camera axis). pitch_down_deg: how far the camera looks below the horizon.

    The depth map may be squashed (256 x 256 for a 4:3 frame); frame_hw gives the true shape.
    """
    half_v = np.tan(np.radians(hfov_deg) / 2.0) * frame_hw[0] / frame_hw[1]
    v = (np.asarray(rows, np.float64) / (h / 2.0) - 1.0) * half_v
    p = np.radians(pitch_down_deg)
    return (v * np.cos(p) + np.sin(p)).astype(np.float32)


def _pairs(n: int, iterations: int) -> np.ndarray:
    """Fixed pseudo-random index pairs (a plain LCG, so the C++ version picks the same ones)."""
    state, out = 1, np.empty((iterations, 2), np.int64)
    for k in range(iterations * 2):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        out[k // 2, k % 2] = (state >> 8) % n
    return out


def fit_line(x: np.ndarray, y: np.ndarray, cfg: HeightConfig) -> Optional[tuple]:
    """(a, b, inlier share) of y = a * x + b with a > 0, or None if too few points agree."""
    best_n, best = 0, None
    for i, j in _pairs(len(x), cfg.iterations):
        dx = x[i] - x[j]
        if abs(dx) < 1e-3:
            continue
        a = (y[i] - y[j]) / dx
        if not a > 0:
            continue
        ok = np.abs(a * x + (y[i] - a * x[i]) - y) < cfg.inlier_frac * y
        n = int(ok.sum())
        if n > best_n:
            best_n, best = n, ok
    if best is None or best_n < cfg.min_inlier_frac * len(x):
        return None
    xs, ys = x[best].astype(np.float64), y[best].astype(np.float64)
    xm, ym = xs.mean(), ys.mean()
    var = ((xs - xm) ** 2).sum()
    if var <= 0:
        return None
    a = float(((xs - xm) * (ys - ym)).sum() / var)
    return (a, float(ym - a * xm), best_n / len(x)) if a > 0 else None


def metres_from_height(rel: np.ndarray, height_m: float, frame_hw: tuple, cfg: HeightConfig,
                       pitch_down_deg: float = 0.0) -> Optional[tuple]:
    """(depth in metres, keep mask: True above the ground), or None when there is no usable depth."""
    if rel.ndim != 2:
        raise ValueError("relative depth must be 2-D")
    if height_m is None or not cfg.min_height_m <= height_m <= cfg.max_height_m:
        return None                      # also catches NaN
    if not abs(pitch_down_deg) <= cfg.max_pitch_deg or not np.isfinite(rel).all():
        return None
    h, w = rel.shape
    r = (np.linspace(cfg.sample_from_row, 1.0, cfg.sample_rows, endpoint=False) * h).astype(int)
    c = ((np.arange(cfg.sample_cols) + 0.5) * w / cfg.sample_cols).astype(int)
    x = rel[np.ix_(r, c)].ravel()
    y = np.repeat(row_slopes(r, h, frame_hw, cfg.hfov_deg, pitch_down_deg) / np.float32(height_m),
                  cfg.sample_cols)
    below = y > 1.0 / cfg.max_depth_m    # rows at or above the horizon cannot show ground
    if below.sum() < len(y) // 4:
        return None
    line = fit_line(x[below], y[below], cfg)
    if line is None:
        return None
    depth = (1.0 / np.maximum(line[0] * rel + line[1], 1.0 / cfg.max_depth_m)).astype(np.float32)
    drop = depth * row_slopes(np.arange(h), h, frame_hw, cfg.hfov_deg, pitch_down_deg)[:, None]
    return depth, height_m - drop > cfg.obstacle_height_m
