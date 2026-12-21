"""Find the ground in a metric depth map, so the road or grass ahead is not taken for an obstacle.

The depth map is turned into 3-D points with a pinhole camera (field of view from config), a plane
is fitted to points in the lower part of the image (RANSAC), and every pixel gets a height above
that plane. Works with camera tilt and roll. Pure numpy.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroundConfig:
    enabled: bool = True
    hfov_deg: float = 90.0          # camera horizontal field of view
    min_height_m: float = 0.5       # pixels higher than this above the ground are obstacles
    sample_from_row: float = 0.5    # fit the plane on points below this fraction of the height
    sample_stride: int = 8          # use every n-th pixel for the fit
    inlier_m: float = 0.15          # point-to-plane distance that counts as on the plane
    iterations: int = 60
    max_tilt_deg: float = 35.0      # plane normal must be within this of the camera's "up"
    min_inlier_frac: float = 0.3    # fewer inliers than this -> no ground found
    max_depth_m: float = 40.0       # only points nearer than this are used for the fit
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> "GroundConfig":
        cfg = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        if not 10.0 <= cfg.hfov_deg < 180.0:
            raise ValueError("hfov_deg must be between 10 and 180")
        return cfg


def intrinsics(h: int, w: int, hfov_deg: float) -> tuple:
    """fx, fy, cx, cy in pixels of an h x w image (square pixels, centred principal point)."""
    fx = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return fx, fx, w / 2.0, h / 2.0


def backproject(depth: np.ndarray, k: tuple) -> np.ndarray:
    """H x W x 3 camera-frame points (x right, y down, z forward) from planar depth."""
    fx, fy, cx, cy = k
    h, w = depth.shape
    u = (np.arange(w, dtype=np.float32) - cx) / fx
    v = (np.arange(h, dtype=np.float32) - cy) / fy
    return np.stack([depth * u[None, :], depth * v[:, None], depth], axis=-1)


def fit_ground(points: np.ndarray, cfg: GroundConfig):
    """RANSAC plane (n, d) with n pointing up (camera y is down), or None if no ground found."""
    if len(points) < 3:
        return None
    rng = np.random.default_rng(cfg.seed)
    cos_max = np.cos(np.radians(cfg.max_tilt_deg))
    best, best_n = None, 0
    idx = rng.integers(0, len(points), size=(cfg.iterations, 3))
    for i, j, k in idx:
        p0, p1, p2 = points[i], points[j], points[k]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        if n[1] > 0:                 # make the normal point up (negative camera y)
            n = -n
        if -n[1] < cos_max:          # too steep to be ground (a wall, a tree trunk)
            continue
        d = -float(n @ p0)
        inl = np.abs(points @ n + d) < cfg.inlier_m
        c = int(inl.sum())
        if c > best_n:
            best_n, best = c, inl
    if best is None or best_n < cfg.min_inlier_frac * len(points):
        return None
    # Refine on all inliers with least squares (SVD of centred points).
    p = points[best]
    centre = p.mean(axis=0)
    n = np.linalg.svd(p - centre, full_matrices=False)[2][-1]
    if n[1] > 0:
        n = -n
    return n.astype(np.float32), float(-(n @ centre))


def obstacle_mask(depth: np.ndarray, cfg: GroundConfig):
    """Boolean H x W mask of pixels above the ground (True = keep), and whether ground was found.

    Without a ground fit every finite pixel is kept, so the caller can fall back to ignoring
    the bottom rows.
    """
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics(h, w, cfg.hfov_deg)
    r0, s = int(h * cfg.sample_from_row), max(1, int(cfg.sample_stride))
    sample = backproject(depth[r0::s, ::s], (fx / s, fy / s, cx / s, (cy - r0) / s)).reshape(-1, 3)
    z = sample[:, 2]
    sample = sample[np.isfinite(z) & (z > 0) & (z < cfg.max_depth_m)]
    plane = fit_ground(sample, cfg)
    if plane is None:
        return np.isfinite(depth), False
    n, d = plane
    # height = n . (z*u, z*v, z) + d, without building the H x W x 3 point array
    u = (np.arange(w, dtype=np.float32) - cx) / fx
    v = (np.arange(h, dtype=np.float32) - cy) / fy
    ray = n[0] * u[None, :] + n[1] * v[:, None] + n[2]
    return depth * ray + d > cfg.min_height_m, True
