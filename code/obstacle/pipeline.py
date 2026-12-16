"""Single-image pipeline: detect -> (segment) -> depth -> distance per object."""
import time
from dataclasses import dataclass

import numpy as np

from .depth import build_depth
from .detector import YoloxDetector
from .distance import inner_box_mask, object_distance
from .segmenter import build_segmenter
from .types import DepthResult, Detection


@dataclass(frozen=True)
class PipelineResult:
    detections: list[Detection]
    depth: DepthResult
    timings_ms: dict[str, float]


def attach_distances(dets: list[Detection], depth: DepthResult, dcfg: dict) -> list[Detection]:
    out = []
    for det in dets:
        region = det.mask if det.mask is not None else inner_box_mask(
            depth.depth.shape, det.box_xyxy, dcfg["box_shrink"])
        dist = object_distance(depth.depth, region, depth.kind,
                               dcfg["percentile"], dcfg["min_pixels"])
        out.append(det.with_distance(dist))
    return out


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.detector = YoloxDetector(cfg)
        self.segmenter = build_segmenter(cfg)
        self.depth = build_depth(cfg)

    def __call__(self, image_bgr: np.ndarray) -> PipelineResult:
        t = {}
        s = time.perf_counter()
        dets = self.detector(image_bgr)
        t["detect"] = (time.perf_counter() - s) * 1e3
        if self.segmenter is not None:
            s = time.perf_counter()
            dets = self.segmenter(image_bgr, dets)
            t["segment"] = (time.perf_counter() - s) * 1e3
        s = time.perf_counter()
        depth = self.depth(image_bgr)
        t["depth"] = (time.perf_counter() - s) * 1e3
        dets = attach_distances(dets, depth, self.cfg["distance"])
        return PipelineResult(detections=dets, depth=depth, timings_ms=t)
