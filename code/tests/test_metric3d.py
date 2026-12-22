"""Tests for the Metric3D option: size choice, metre scaling and the config loader (no model code)."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from realtime.sizes import (DAV2_SIZES, METRIC3D_SIZES, depth_scale, onnx_name,  # noqa: E402
                            pick_depth_size)


def test_metric3d_sizes_are_near_4_3_and_multiples_of_28():
    for h, w in METRIC3D_SIZES.values():
        assert h % 28 == 0 and w % 28 == 0
        assert abs(w / h - 4 / 3) < 0.02


def test_pick_depth_size_defaults_to_first():
    assert pick_depth_size("metric3d") == ("560", (420, 560))
    assert pick_depth_size("dav2") == ("518", DAV2_SIZES["518"])
    assert pick_depth_size("metric3d", "616") == ("616", (616, 812))
    assert pick_depth_size("vda") == ("518", (392, 518))
    assert pick_depth_size("metric3d", "448") == ("448", (336, 448))
    with pytest.raises(ValueError):
        pick_depth_size("metric3d", "518")


def test_depth_scale():
    assert depth_scale("dav2", 518, 90.0) == 1.0
    # 90 deg HFOV at 560 px wide: fx = 280 px -> x0.28 of the canonical 1000 px camera
    assert math.isclose(depth_scale("metric3d", 560, 90.0), 0.28, rel_tol=1e-9)
    with pytest.raises(ValueError):
        depth_scale("metric3d", 560, 180.0)


def test_onnx_names():
    assert onnx_name("metric3d", "560") == "metric3d_vits_420x560.onnx"
    assert onnx_name("dav2", "392") == "dav2_vits_metric_294x392.onnx"
    assert onnx_name("vda", "518") == "vda_vits_metric_392x518_stream.onnx"
    assert onnx_name("vda1", "518") == "vda_vits_metric_392x518_single.onnx"


def test_load_py_config_merges_bases(tmp_path):
    pytest.importorskip("torch")
    from realtime.export_metric3d import _attr, load_py_config
    (tmp_path / "base.py").write_text("model = dict(a=1, head=dict(iters=8, ch=4))\nmax_value = 80\n")
    (tmp_path / "main.py").write_text("_base_ = ['base.py']\nimport numpy as np\n"
                                      "model = dict(head=dict(iters=4))\n")
    cfg = _attr(load_py_config(tmp_path / "main.py"))
    assert cfg.model.a == 1 and cfg.model.head.iters == 4 and cfg.model.head.ch == 4
    assert cfg.max_value == 80 and "np" not in cfg


def test_get_func_stand_in():
    pytest.importorskip("torch")
    from realtime.export_metric3d import _get_func
    assert _get_func("os.path.join") is __import__("os").path.join
    assert _get_func("") is None
    with pytest.raises(RuntimeError):
        _get_func("os.path.no_such_function")


def test_vda_window_matches_upstream_rule():
    vs = pytest.importorskip("realtime.vda_stream")
    w = vs.VdaWindow()
    w.start(0)
    assert w.inputs() == [0] * 31
    freed_all = []
    for frame in range(1, 60):
        assert len(w.inputs()) == 31
        freed_all += w.push(frame)
        # upstream: window grows to 42 entries, then drops its second entry each frame
        assert len(w.entries) == min(32 + frame, 42)
    assert w.entries[0] == 0 and w.entries[-1] == 59
    assert w.inputs()[2:] == list(range(31, 60))
    assert 0 not in freed_all and len(freed_all) == len(set(freed_all))
