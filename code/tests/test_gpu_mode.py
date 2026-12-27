import cv2
import numpy as np
import pytest

from obstacle.coco_classes import COCO_CLASSES
from realtime.detector_engine import DetectorEngine
from realtime.modes import apply_mode
from realtime.post import RFDETR_CLASS_IDS, rfdetr_decode
from realtime.prep import rfdetr_input
from realtime.sizes import DETECTORS, RFDETR_SIZE, YOLOX_SIZE, detector_size, onnx_name


def test_mode_picks_models_and_explicit_choice_wins():
    assert apply_mode("edge", None, None) == ("yolox_tiny", "midas")      # the default is unchanged
    assert apply_mode("gpu", None, None) == ("rfdetr_large", "vda1")
    assert apply_mode("gpu", "yolox", None) == ("yolox", "vda1")
    assert apply_mode("gpu", None, "dav2") == ("rfdetr_large", "dav2")
    with pytest.raises(ValueError):
        apply_mode("cloud", None, None)


def test_detector_names_and_sizes():
    assert DETECTORS[0] == "yolox_tiny" and "rfdetr_large" in DETECTORS
    assert onnx_name("rfdetr_large") == "rfdetr_large_896.onnx"
    assert detector_size("rfdetr_large") == RFDETR_SIZE and detector_size("yolox") == YOLOX_SIZE


def test_rfdetr_input_squashes_normalises_and_fills_buffer():
    frame = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(cv2.resize(frame, (32, 32)), cv2.COLOR_BGR2RGB)
    ref = ((rgb / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None]
    buf = np.zeros((1, 3, 32, 32), np.float32)
    assert rfdetr_input(frame, 32, out=buf) is buf
    assert np.abs(buf - ref).max() < 1e-4
    with pytest.raises(ValueError):
        rfdetr_input(np.zeros((10, 10), np.uint8), 32)


def test_class_table_maps_coco_numbers_to_project_names():
    assert len(RFDETR_CLASS_IDS) == 91
    assert COCO_CLASSES[RFDETR_CLASS_IDS[1]] == "person"
    assert COCO_CLASSES[RFDETR_CLASS_IDS[13]] == "stop sign"
    assert COCO_CLASSES[RFDETR_CLASS_IDS[90]] == "toothbrush"
    used = [i for i in RFDETR_CLASS_IDS if i >= 0]
    assert used == list(range(80))
    assert all(RFDETR_CLASS_IDS[i] == -1 for i in (0, 12, 26, 83))      # numbers COCO never used


def _raw(n=4):
    dets = np.tile(np.float32([0.5, 0.5, 0.2, 0.4]), (n, 1))
    return dets, np.full((n, 91), -10.0, np.float32)


def test_rfdetr_decode_box_score_class_and_order():
    dets, logits = _raw()
    logits[1, 1] = 0.0                    # person, score 0.5
    logits[2, 3] = 2.0                    # car, score 0.88
    boxes = rfdetr_decode(dets, logits, (100, 200), conf=0.35)
    assert [COCO_CLASSES[b.class_id] for b in boxes] == ["car", "person"]
    assert boxes[1].score == pytest.approx(0.5)
    assert boxes[1].xyxy == pytest.approx((80, 30, 120, 70))
    assert [b.class_id for b in rfdetr_decode(dets, logits, (100, 200), 0.35, {0})] == [0]
    assert rfdetr_decode(dets, logits, (100, 200), 0.95) == []


def test_rfdetr_decode_ignores_unused_classes_clips_and_checks_shapes():
    dets, logits = _raw()
    logits[0, 12] = 9.0                   # a number COCO never used must not hide the real class
    logits[0, 1] = 1.0
    dets[0] = (0.0, 0.5, 0.2, 0.4)
    boxes = rfdetr_decode(dets, logits, (100, 200), 0.35)
    assert len(boxes) == 1 and boxes[0].class_id == 0 and boxes[0].xyxy[0] == 0.0
    with pytest.raises(ValueError):
        rfdetr_decode(dets, logits[:, :80], (100, 200), 0.35)
    dets[0, 0] = np.nan
    assert rfdetr_decode(dets, logits, (100, 200), 0.35) == []


class FakeEngine:
    def __init__(self, shape, outputs):
        self.buf, self.outputs = np.zeros(shape, np.float32), outputs

    def input(self):
        return self.buf

    def output(self, name):
        return self.outputs[name]


def test_detector_engine_runs_rfdetr_steps_and_copies_the_output():
    dets, logits = _raw()
    logits[0, 1] = 3.0
    eng = FakeEngine((1, 3, RFDETR_SIZE, RFDETR_SIZE), {"dets": dets[None], "labels": logits[None]})
    det = DetectorEngine("rfdetr_large", eng)
    state = det.prepare(np.full((100, 200, 3), 255, np.uint8))
    raw = det.raw()
    logits[:] = -10.0                     # the next frame overwrites the engine's buffer
    boxes = det.decode(raw, state, (100, 200), 0.35, 0.45, None)
    assert eng.buf.max() > 2 and len(boxes) == 1 and boxes[0].class_id == 0


def test_detector_engine_runs_yolox_steps():
    raw = np.zeros((1, 3549, 85), np.float32)
    raw[0, 0, 4:6] = 0.9
    eng = FakeEngine((1, 3, YOLOX_SIZE, YOLOX_SIZE), {"raw": raw})
    det = DetectorEngine("yolox_tiny", eng)
    state = det.prepare(np.zeros((480, 640, 3), np.uint8))
    assert state == pytest.approx(0.65)
    assert len(det.decode(det.raw(), state, (480, 640), 0.35, 0.45, None)) == 1
    with pytest.raises(ValueError):
        DetectorEngine("other", eng)
