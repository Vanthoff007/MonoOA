import numpy as np

from realtime.advisor import FORWARD, AdvisorConfig, decide
from realtime.ground import GroundConfig, intrinsics, obstacle_mask

H, W, CAM_H = 96, 128, 2.0


def flat_ground(far=100.0, roll_px=0):
    """Planar depth of a level camera CAM_H above flat ground (optionally a little rolled)."""
    fx, fy, cx, cy = intrinsics(H, W, 90.0)
    v = np.arange(H, dtype=np.float32)[:, None] - cy + roll_px * (np.arange(W) - cx)[None, :] / W
    with np.errstate(divide="ignore"):
        d = np.where(v > 0.5, CAM_H * fy / np.maximum(v, 1e-3), far)
    return np.minimum(d, far).astype(np.float32)


def test_flat_ground_is_removed_and_path_is_clear():
    d = flat_ground()
    keep, found = obstacle_mask(d, GroundConfig())
    assert found
    assert not keep[H - 10:, :].any()                  # near ground rows dropped
    assert decide(d, AdvisorConfig(), keep_mask=keep).command == FORWARD
    # Without ground removal the road a few metres ahead looks like an obstacle.
    assert decide(d, AdvisorConfig(ignore_bottom_rows=0)).command != FORWARD


def test_wall_ahead_is_kept():
    d = flat_ground()
    d[20:70, 50:80] = 6.0                               # a wall 6 m ahead, standing on the ground
    keep, found = obstacle_mask(d, GroundConfig())
    assert found and keep[30:60, 55:75].all()
    assert decide(d, AdvisorConfig(), keep_mask=keep).command != FORWARD


def test_rolled_camera_still_finds_ground():
    keep, found = obstacle_mask(flat_ground(roll_px=10), GroundConfig())
    assert found and keep[H - 8:, :].mean() < 0.05


def test_no_ground_falls_back():
    d = np.full((H, W), 5.0, np.float32)               # a wall filling the view
    keep, found = obstacle_mask(d, GroundConfig())
    assert not found and keep.all()
