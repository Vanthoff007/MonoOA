import numpy as np
import pytest

from realtime.advisor import (FORWARD, LEFT, RIGHT, SLOW, STOP, UP, AdvisorConfig,
                              CommandFilter, decide, sector_distances)
from realtime.render import compose

CFG = AdvisorConfig()  # 3 x 3, bottom row ignored, stop 10 m, slow 20 m, clear 20 m


def scene(far=50.0, **cells):
    """90 x 90 depth map; cells like c11=5.0 set sector (row 1, col 1)."""
    d = np.full((90, 90), far, np.float32)
    for k, v in cells.items():
        r, c = int(k[1]), int(k[2])
        d[r * 30:(r + 1) * 30, c * 30:(c + 1) * 30] = v
    return d


def test_sector_distances_percentile_and_nan():
    d = scene(c00=3.0)
    d[30:60, 60:90] = np.nan
    s = sector_distances(d, 3, 3, 5.0)
    assert s[0, 0] == pytest.approx(3.0)
    assert np.isnan(s[1, 2])
    assert s[2, 2] == pytest.approx(50.0)


def test_clear_path_goes_forward_and_ground_is_ignored():
    d = scene(c20=1.0, c21=1.0, c22=1.0)          # ground right under the camera
    assert decide(d, CFG).command == FORWARD


def test_slow_band():
    assert decide(scene(c11=15.0), CFG).command == SLOW


@pytest.mark.parametrize("cells, expected", [
    (dict(c11=5.0, c10=5.0, c12=40.0, c01=40.0), RIGHT),
    (dict(c11=5.0, c12=5.0, c10=40.0, c01=40.0, c00=40.0, c02=5.0), LEFT),
    (dict(c11=5.0, c10=5.0, c12=5.0), UP),
    (dict(c11=5.0, c10=5.0, c12=5.0, c00=5.0, c01=5.0, c02=5.0), STOP),
])
def test_blocked_path_picks_clearest_side(cells, expected):
    assert decide(scene(**cells), CFG).command == expected


def test_person_in_path_blocks_even_if_depth_is_clear():
    d = decide(scene(), CFG, people_ahead_m=[12.0])
    assert d.command != FORWARD and "person" in d.reason


def test_config_validation():
    with pytest.raises(ValueError):
        AdvisorConfig.from_dict({"cols": 4})
    with pytest.raises(ValueError):
        AdvisorConfig.from_dict({"stop_m": 30.0, "slow_m": 20.0})
    assert AdvisorConfig.from_dict({"stop_m": 8, "unknown": 1}).stop_m == 8


def test_command_filter_holds_but_stops_at_once():
    f = CommandFilter(3)
    assert f(FORWARD) == FORWARD
    assert f(LEFT) == FORWARD and f(LEFT) == FORWARD and f(LEFT) == LEFT
    assert f(STOP) == STOP
    assert f(FORWARD) == STOP


def test_compose_side_by_side():
    frame = np.zeros((48, 64, 3), np.uint8)
    d = decide(scene(), CFG)
    out = compose(frame, scene(), d, d.command, 80.0, 30.0, np.ones((90, 90), bool))
    assert out.shape == (48, 128, 3)


def test_margin_makes_advisor_more_cautious():
    d = scene(c11=12.0)                              # 12 m ahead: SLOW without a margin
    assert decide(d, CFG).command == SLOW
    assert decide(d, AdvisorConfig(distance_margin=1.5)).command != SLOW   # 12 < 10 x 1.5
    with pytest.raises(ValueError):
        AdvisorConfig.from_dict({"distance_margin": 0.8})
