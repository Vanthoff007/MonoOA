"""Compare engine outputs with the PyTorch FP32 reference. Pure numpy/OpenCV."""
import cv2
import numpy as np

from .post import Box


def abs_rel(pred: np.ndarray, ref: np.ndarray) -> float:
    """Mean |pred - ref| / ref over pixels where ref is positive and both are finite."""
    if pred.shape != ref.shape:
        pred = cv2.resize(pred.astype(np.float32), (ref.shape[1], ref.shape[0]),
                          interpolation=cv2.INTER_LINEAR)
    ok = np.isfinite(pred) & np.isfinite(ref) & (ref > 0)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(pred[ok] - ref[ok]) / ref[ok]))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(ref: list[Box], test: list[Box], iou_min: float = 0.5) -> list[tuple[int, int]]:
    """Greedy one-to-one matches (ref index, test index) with the same class and IoU >= iou_min."""
    pairs = sorted(((iou(r.xyxy, t.xyxy), i, j) for i, r in enumerate(ref)
                    for j, t in enumerate(test) if r.class_id == t.class_id), reverse=True)
    used_r, used_t, out = set(), set(), []
    for score, i, j in pairs:
        if score < iou_min or i in used_r or j in used_t:
            continue
        used_r.add(i)
        used_t.add(j)
        out.append((i, j))
    return sorted(out)
