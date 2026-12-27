"""Tests for metres from the flight height, the telemetry input and the no-depth rule."""
import math

import numpy as np
import pytest

from realtime.advisor import STOP, AdvisorConfig, no_depth
from realtime.height_scale import HeightConfig, metres_from_height, row_slopes
from realtime.telemetry import Telemetry

CFG = HeightConfig()
HW = (480, 640)


def scene(height, pitch=0.0, wall_m=None, a=0.002, b=-0.3, n=256):
    """Made-up MiDaS output (inverse depth, unknown scale and shift) of flat ground, and true depth."""
    drop = row_slopes(np.arange(n), n, HW, CFG.hfov_deg, pitch)
    inv = np.repeat(np.maximum(drop / height, 1 / CFG.max_depth_m)[:, None], n, axis=1)
    if wall_m:
        inv[:, 100:150] = np.maximum(inv[:, 100:150], 1 / wall_m)
    return ((inv - b) / a).astype(np.float32), 1 / inv


@pytest.mark.parametrize("height,pitch", [(2.7, 0.0), (1.5, 0.0), (5.0, 0.0), (2.7, 12.0), (2.7, -4.0)])
def test_recovers_metres_and_ground(height, pitch):
    rel, true = scene(height, pitch, wall_m=6.0)
    depth, keep = metres_from_height(rel, height, HW, CFG, pitch)
    assert np.allclose(depth, true, rtol=0.02)
    assert not keep[-1, 0] and keep[128, 125]      # ground dropped, wall kept
    assert keep[0].all()                           # sky and far things are never ground


def test_wrong_height_scales_depth():
    rel, true = scene(2.7)
    depth, _ = metres_from_height(rel, 5.4, HW, CFG)
    assert np.isclose(depth[-1, 0], 2 * true[-1, 0], rtol=0.02)


@pytest.mark.parametrize("height", [None, math.nan, 0.0, -2.0, 0.5, 50.0])
def test_bad_height_gives_no_depth(height):
    assert metres_from_height(scene(2.7)[0], height, HW, CFG) is None


@pytest.mark.parametrize("pitch", [math.nan, 60.0, -30.0])
def test_bad_pitch_gives_no_depth(pitch):
    assert metres_from_height(scene(2.7)[0], 2.7, HW, CFG, pitch) is None


def test_no_ground_gives_no_depth():
    rng = np.random.default_rng(0)
    assert metres_from_height(np.zeros((256, 256), np.float32), 2.7, HW, CFG) is None
    assert metres_from_height(rng.random((256, 256), np.float32), 2.7, HW, CFG) is None
    assert metres_from_height(-scene(2.7)[0], 2.7, HW, CFG) is None      # upside down
    bad = scene(2.7)[0]
    bad[3, 3] = np.nan
    assert metres_from_height(bad, 2.7, HW, CFG) is None


def test_no_depth_means_stop():
    d = no_depth(AdvisorConfig(), "test")
    assert d.command == STOP and np.isnan(d.sectors).all()


def test_telemetry(tmp_path):
    assert Telemetry(2.7)[999].height_m == 2.7
    f = tmp_path / "t.csv"
    f.write_text("height_m,pitch_down_deg\n2.5,3\n,\n")
    t = Telemetry(csv_path=f)
    assert t[0] == (2.5, 3.0) and math.isnan(t[1].height_m)
    assert math.isnan(t[2].height_m)               # past the end: unknown, not the last value
    f.write_text("altitude\n3\n")
    with pytest.raises(ValueError):
        Telemetry(csv_path=f)
    with pytest.raises(ValueError):
        Telemetry()


def test_config_checks():
    for bad in ({"hfov_deg": 200}, {"min_height_m": 5, "max_height_m": 2}, {"sample_from_row": 0.4}):
        with pytest.raises(ValueError):
            HeightConfig.from_dict(bad)
