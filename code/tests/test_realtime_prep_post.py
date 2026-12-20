import numpy as np
import pytest

from realtime.post import Box, box_distance, yolox_decode, yolox_grids
from realtime.prep import dav2_input, yolox_input
from realtime.stats import format_table, summarize_ms


def test_yolox_input_shape_ratio_and_padding():
    frame = np.full((480, 640, 3), 10, np.uint8)
    blob, ratio = yolox_input(frame, 416)
    assert blob.shape == (1, 3, 416, 416) and blob.dtype == np.float32
    assert ratio == pytest.approx(0.65)
    assert blob[0, 0, 0, 0] == 10 and blob[0, 0, 415, 0] == 114  # image top, padding bottom


def test_dav2_input_normalises_and_checks_multiple_of_14():
    frame = np.zeros((480, 640, 3), np.uint8)
    x = dav2_input(frame, 392, 518)
    assert x.shape == (1, 3, 392, 518)
    assert x[0, 0, 0, 0] == pytest.approx(-0.485 / 0.229, rel=1e-5)
    with pytest.raises(ValueError):
        dav2_input(frame, 390, 518)


def test_dav2_input_matches_reference_normalisation_and_fills_buffer():
    import cv2
    frame = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(cv2.resize(frame, (518, 392), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    ref = ((rgb / 255.0 - mean) / std).transpose(2, 0, 1)[None]
    buf = np.zeros((1, 3, 392, 518), np.float32)
    out = dav2_input(frame, 392, 518, out=buf)
    assert out is buf and np.abs(buf - ref).max() < 1e-4
    with pytest.raises(ValueError):
        dav2_input(frame, 392, 518, out=np.zeros((1, 3, 10, 10), np.float32))


def test_yolox_input_matches_letterbox_and_fills_buffer():
    from obstacle.preprocess import letterbox
    frame = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    ref, r_ref = letterbox(frame, 416)
    buf = np.zeros((1, 3, 416, 416), np.float32)
    out, r = yolox_input(frame, 416, out=buf)
    assert out is buf and r == r_ref and np.array_equal(buf[0], ref)


def test_prep_rejects_bad_frames():
    with pytest.raises(ValueError):
        yolox_input(np.zeros((10, 10), np.uint8), 416)
    with pytest.raises(ValueError):
        dav2_input(None, 392, 518)


def test_grids_cover_all_strides():
    grids, strides = yolox_grids(416)
    assert grids.shape == (52 * 52 + 26 * 26 + 13 * 13, 2)
    assert strides[0, 0] == 8 and strides[-1, 0] == 32
    assert tuple(grids[1]) == (1, 0)  # x moves fastest, as in upstream meshgrid order


def _raw_with_one_box(grids, cell, cls=0, obj=0.9, cls_p=0.9, num_classes=80):
    raw = np.zeros((grids.shape[0], 5 + num_classes), np.float32)
    raw[cell, 0:2] = 0.5            # centre in the middle of the cell
    raw[cell, 2:4] = np.log(4.0)    # w = h = 4 * stride
    raw[cell, 4] = obj
    raw[cell, 5 + cls] = cls_p
    return raw


def test_decode_one_box_maps_back_to_frame():
    grids, strides = yolox_grids(416)
    cell = 10 * 52 + 20             # stride 8, x=20, y=10
    raw = _raw_with_one_box(grids, cell)
    boxes = yolox_decode(raw, grids, strides, ratio=0.5, frame_hw=(1000, 1000), conf=0.3, nms=0.45)
    assert len(boxes) == 1
    cx, cy = (20.5 * 8) / 0.5, (10.5 * 8) / 0.5
    assert boxes[0].xyxy == pytest.approx((cx - 32, cy - 32, cx + 32, cy + 32))
    assert boxes[0].score == pytest.approx(0.81) and boxes[0].class_id == 0


def test_decode_threshold_keep_ids_and_nms():
    grids, strides = yolox_grids(416)
    raw = _raw_with_one_box(grids, 100)
    raw[101] = raw[100]; raw[101, 4] = 0.8       # overlapping, lower score -> suppressed
    assert len(yolox_decode(raw, grids, strides, 1.0, (416, 416), 0.3, 0.45)) == 1
    assert yolox_decode(raw, grids, strides, 1.0, (416, 416), 0.95, 0.45) == []
    assert yolox_decode(raw, grids, strides, 1.0, (416, 416), 0.3, 0.45, keep_ids={2}) == []
    with pytest.raises(ValueError):
        yolox_decode(raw[:-1], grids, strides, 1.0, (416, 416), 0.3, 0.45)


def test_box_distance_scales_box_to_depth_map():
    depth = np.full((240, 320), 50.0, np.float32)
    depth[60:120, 80:160] = 5.0                     # object area in depth-map pixels
    d = box_distance(depth, (160, 120, 320, 240), (480, 640), shrink=0.2, percentile=10, min_pixels=20)
    assert d == pytest.approx(5.0)


def test_box_distance_ignores_invalid_and_needs_pixels():
    depth = np.full((10, 10), np.nan, np.float32)
    assert box_distance(depth, (0, 0, 10, 10), (10, 10), 0.0, 10, 1) is None
    depth[:] = 3.0
    assert box_distance(depth, (0, 0, 2, 2), (10, 10), 0.0, 10, 20) is None
    assert box_distance(depth, (0, 0, 10, 10), (10, 10), 0.0, 10, 20) == pytest.approx(3.0)


def test_summary_skips_warmup_and_formats():
    s = summarize_ms({"a": [100.0, 1.0, 3.0], "empty": []}, skip=1)
    assert s["a"]["mean"] == pytest.approx(2.0) and s["a"]["n"] == 2 and "empty" not in s
    assert "| a | 2.00 |" in format_table(s)
    assert Box((0, 0, 1, 1), 0.5, 0).distance is None
