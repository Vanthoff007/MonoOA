"""Post-processing for the exported models. Pure numpy/OpenCV, no torch."""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

YOLOX_STRIDES = (8, 16, 32)
# RF-DETR scores COCO's original category numbers (1 = person ... 90 = toothbrush). COCO never used
# these numbers; the other 80 are our classes in the same order.
_COCO_UNUSED = {0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
_USED = [i for i in range(91) if i not in _COCO_UNUSED]
RFDETR_CLASS_IDS = tuple(_USED.index(i) if i in _USED else -1 for i in range(91))


@dataclass(frozen=True)
class Box:
    """One detection in frame pixels, with an optional distance in metres."""

    xyxy: tuple[float, float, float, float]
    score: float
    class_id: int
    distance: Optional[float] = None


def yolox_grids(size: int, strides=YOLOX_STRIDES) -> tuple[np.ndarray, np.ndarray]:
    """Grid cell offsets (N x 2, x then y) and strides (N x 1) in the head's output order."""
    grids, steps = [], []
    for s in strides:
        n = size // s
        ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xs, ys), axis=-1).reshape(-1, 2))
        steps.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(steps).astype(np.float32)


def yolox_decode(raw: np.ndarray, grids: np.ndarray, strides: np.ndarray, ratio: float,
                 frame_hw: tuple[int, int], conf: float, nms: float,
                 keep_ids: Optional[set[int]] = None) -> list[Box]:
    """Turn raw YOLOX head output (N x (5 + classes), already sigmoid on obj/cls) into boxes.

    Same maths as upstream `decode_outputs` + `postprocess` (class-aware NMS).
    """
    raw = np.asarray(raw, dtype=np.float32).reshape(-1, raw.shape[-1])
    if raw.shape[0] != grids.shape[0]:
        raise ValueError(f"YOLOX output has {raw.shape[0]} rows, grid has {grids.shape[0]}")
    cls_scores = raw[:, 5:]
    cls_id = cls_scores.argmax(1)
    score = raw[:, 4] * cls_scores[np.arange(raw.shape[0]), cls_id]
    sel = score >= conf
    if keep_ids:
        sel &= np.isin(cls_id, list(keep_ids))
    if not sel.any():
        return []
    xy = (raw[sel, 0:2] + grids[sel]) * strides[sel]
    wh = np.exp(raw[sel, 2:4]) * strides[sel]
    xyxy = np.concatenate((xy - wh / 2, xy + wh / 2), axis=1) / ratio
    h, w = frame_hw
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    score, cls_id = score[sel], cls_id[sel]
    inside = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])   # drop boxes in the padding
    xyxy, score, cls_id = xyxy[inside], score[inside], cls_id[inside]
    if not len(score):
        return []
    xywh = np.concatenate((xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]), axis=1)
    idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), score.tolist(), cls_id.tolist(), conf, nms)
    idx = np.asarray(idx, dtype=int).reshape(-1)
    idx = idx[np.argsort(-score[idx])]
    return [Box(tuple(float(v) for v in xyxy[i]), float(score[i]), int(cls_id[i])) for i in idx]


def rfdetr_decode(dets: np.ndarray, logits: np.ndarray, frame_hw: tuple[int, int], conf: float,
                  keep_ids: Optional[set[int]] = None) -> list[Box]:
    """Turn RF-DETR output into boxes: dets N x 4 (centre x, y, width, height as fractions of the
    frame), logits N x 91 (before the sigmoid). One box per object by design, so no NMS.
    """
    if dets.ndim != 2 or dets.shape[1] != 4 or logits.shape != (dets.shape[0], len(RFDETR_CLASS_IDS)):
        raise ValueError(f"unexpected RF-DETR output shapes {dets.shape} and {logits.shape}")
    scores = logits[:, _USED].astype(np.float32)
    cls_id = scores.argmax(1)
    score = 1.0 / (1.0 + np.exp(-scores[np.arange(len(scores)), cls_id]))
    sel = (score >= conf) & np.isfinite(dets).all(1)
    if keep_ids:
        sel &= np.isin(cls_id, list(keep_ids))
    centre, half = dets[sel, :2], dets[sel, 2:] / 2
    h, w = frame_hw
    xyxy = np.concatenate((centre - half, centre + half), axis=1).clip(0, 1) * np.float32([w, h, w, h])
    score, cls_id = score[sel], cls_id[sel]
    return [Box(tuple(float(v) for v in xyxy[i]), float(score[i]), int(cls_id[i]))
            for i in np.argsort(-score)
            if xyxy[i, 2] > xyxy[i, 0] and xyxy[i, 3] > xyxy[i, 1]]


def box_distance(depth: np.ndarray, box_xyxy, frame_hw: tuple[int, int], shrink: float,
                 percentile: float, min_pixels: int) -> Optional[float]:
    """Nearest-surface distance of one box, read from a depth map at model resolution.

    The box (frame pixels) is scaled to the depth map, trimmed by `shrink` per side, and the
    `percentile`-th of the positive, finite depths inside is returned. This skips upsampling
    the depth map to frame size. `min_pixels` counts frame pixels, scaled to the depth map.
    """
    dh, dw = depth.shape
    fh, fw = frame_hw
    sx, sy = dw / fw, dh / fh
    x1, y1, x2, y2 = box_xyxy
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    c1 = int(np.clip(np.floor((x1 + dx) * sx), 0, dw))
    r1 = int(np.clip(np.floor((y1 + dy) * sy), 0, dh))
    c2 = int(np.clip(np.ceil((x2 - dx) * sx), 0, dw))
    r2 = int(np.clip(np.ceil((y2 - dy) * sy), 0, dh))
    values = depth[r1:r2, c1:c2].ravel()
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < max(1, int(round(min_pixels * sx * sy))):
        return None
    return float(np.percentile(values, percentile))
