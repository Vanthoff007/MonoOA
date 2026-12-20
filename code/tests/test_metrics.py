import numpy as np
import pytest

from evaluation.metrics import (align_inverse_depth, align_metric_depth, depth_errors,
                                inverse_to_depth, summarise)


def test_depth_errors_perfect_and_known():
    gt = np.array([1.0, 2.0, 4.0])
    assert depth_errors(gt, gt) == {"abs_rel": 0.0, "rmse": 0.0, "delta1": 1.0, "n": 3}
    e = depth_errors(np.array([2.0, 2.0, 4.0]), gt)
    assert e["abs_rel"] == pytest.approx(1 / 3)
    assert e["rmse"] == pytest.approx(np.sqrt(1 / 3))
    assert e["delta1"] == pytest.approx(2 / 3)


def test_depth_errors_rejects_bad_input():
    with pytest.raises(ValueError):
        depth_errors(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        depth_errors(np.ones(2), np.ones(3))


def test_alignment_recovers_scale_and_shift():
    gt = np.linspace(2.0, 50.0, 200)
    pred_inv = (1.0 / gt - 0.01) / 3.0  # s = 3, t = 0.01
    s, t = align_inverse_depth(pred_inv, gt)
    assert s == pytest.approx(3.0) and t == pytest.approx(0.01)
    assert np.allclose(inverse_to_depth(pred_inv, s, t, 80.0), gt)


def test_inverse_to_depth_caps_far_values():
    assert inverse_to_depth(np.array([-1.0]), 1.0, 0.0, 80.0)[0] == pytest.approx(80.0)


def test_summarise_means():
    s = summarise([{"abs_rel": 0.1, "n": 5}, {"abs_rel": 0.3, "n": 9}])
    assert s == {"abs_rel": pytest.approx(0.2), "images": 2}
    assert summarise([]) == {"images": 0}


def test_align_metric_depth_removes_scale_error():
    gt = np.linspace(2.0, 50.0, 100).reshape(10, 10)
    pred = 1.4 * gt  # metric model that reads everything 40 % too far
    valid = np.ones_like(gt, dtype=bool)
    assert np.allclose(align_metric_depth(pred, gt, valid, 80.0), gt)
