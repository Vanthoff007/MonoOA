import numpy as np
import pytest

from obstacle.distance import inner_box_mask, object_distance
from obstacle.pipeline import attach_distances
from obstacle.types import DepthResult, Detection

DCFG = {"percentile": 10.0, "box_shrink": 0.2, "min_pixels": 5}


def test_inner_box_mask_trims_each_side():
    m = inner_box_mask((100, 100), (10, 20, 60, 70), shrink=0.2)
    rows, cols = np.where(m)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (30, 59, 20, 49)


def test_inner_box_mask_clips_to_image():
    m = inner_box_mask((50, 50), (-20, -20, 80, 80), shrink=0.0)
    assert m.all()


def test_metric_uses_low_percentile_and_ignores_invalid():
    depth = np.array([[1.0, 2.0, 3.0, 4.0, 0.0, np.nan, 5.0]])
    region = np.ones_like(depth, dtype=bool)
    assert object_distance(depth, region, "metric", 0.0, 1) == pytest.approx(1.0)
    assert object_distance(depth, region, "metric", 50.0, 1) == pytest.approx(3.0)


def test_inverse_relative_picks_near_side():
    depth = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    region = np.ones_like(depth, dtype=bool)
    assert object_distance(depth, region, "inverse_relative", 0.0, 1) == pytest.approx(5.0)


def test_too_few_pixels_gives_none():
    depth = np.ones((4, 4))
    region = np.zeros((4, 4), dtype=bool)
    region[0, 0] = True
    assert object_distance(depth, region, "metric", 10.0, 2) is None


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        object_distance(np.ones((2, 2)), np.ones((3, 3), bool), "metric", 10, 1)
    with pytest.raises(ValueError):
        object_distance(np.ones((2, 2)), np.ones((2, 2), bool), "other", 10, 1)


def test_attach_distances_prefers_mask_over_box():
    depth = np.full((20, 20), 10.0)
    depth[0:5, 0:5] = 2.0
    mask = np.zeros((20, 20), dtype=bool)
    mask[0:5, 0:5] = True
    with_mask = Detection((0, 0, 20, 20), 0.9, 0, "person", mask=mask)
    box_only = Detection((0, 0, 20, 20), 0.9, 0, "person")
    out = attach_distances([with_mask, box_only], DepthResult(depth, "metric"), DCFG)
    assert out[0].distance == pytest.approx(2.0)
    assert out[1].distance == pytest.approx(10.0)  # inner box avoids the near corner
    assert with_mask.distance is None  # inputs are not changed
