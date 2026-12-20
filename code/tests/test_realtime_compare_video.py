import cv2
import numpy as np
import pytest

from realtime.compare import abs_rel, iou, match_boxes
from realtime.post import Box
from realtime.sizes import DAV2_SIZES, onnx_name
from realtime.video_source import VideoSource, frame_ok


def test_abs_rel_masks_invalid_and_resizes():
    ref = np.array([[1.0, 2.0], [0.0, np.nan]], np.float32)
    pred = np.array([[1.1, 2.0], [5.0, 1.0]], np.float32)
    assert abs_rel(pred, ref) == pytest.approx(0.05)
    assert abs_rel(np.full((4, 4), 2.0, np.float32), np.full((2, 2), 1.0, np.float32)) == pytest.approx(1.0)
    assert np.isnan(abs_rel(pred, np.zeros_like(ref)))


def test_iou_and_matching_is_one_to_one_and_class_aware():
    assert iou((0, 0, 2, 2), (1, 0, 3, 2)) == pytest.approx(1 / 3)
    ref = [Box((0, 0, 10, 10), 0.9, 0), Box((20, 20, 30, 30), 0.9, 1)]
    test = [Box((0, 0, 10, 11), 0.8, 0), Box((0, 0, 10, 10), 0.7, 0), Box((20, 20, 30, 30), 0.9, 2)]
    assert match_boxes(ref, test) == [(0, 1)]


def test_sizes_are_multiples_of_14_and_near_4_3():
    for h, w in DAV2_SIZES.values():
        assert h % 14 == 0 and w % 14 == 0 and abs(w / h - 4 / 3) < 0.02
    assert onnx_name("dav2", "518") == "dav2_vits_metric_392x518.onnx"


def test_video_source_reads_all_frames_and_limits(tmp_path):
    path = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    assert w.isOpened()
    for i in range(7):
        w.write(np.full((48, 64, 3), i * 30, np.uint8))
    w.release()
    src = VideoSource(path)
    frames = [f for f, ms in src]
    src.close()
    assert len(frames) == 7 and all(frame_ok(f, (64, 48)) for f in frames)
    src = VideoSource(path, max_frames=3)
    assert len(list(src)) == 3
    src.close()


def test_video_source_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoSource(str(tmp_path / "missing.avi"))
