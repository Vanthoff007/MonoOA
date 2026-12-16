"""Draw results for a quick visual check."""
import cv2
import numpy as np

from .types import DepthResult, Detection


def colorize_depth(result: DepthResult) -> np.ndarray:
    d = result.depth.astype(np.float32)
    lo, hi = np.nanpercentile(d, 1), np.nanpercentile(d, 99)
    norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    if result.kind == "metric":  # make near = bright for both kinds
        norm = 1.0 - norm
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def format_distance(det: Detection, kind: str) -> str:
    if det.distance is None:
        return "n/a"
    return f"{det.distance:.1f} m" if kind == "metric" else f"rel {det.distance:.2f}"


def draw(image_bgr: np.ndarray, dets: list[Detection], kind: str) -> np.ndarray:
    out = image_bgr.copy()
    for det in dets:
        if det.mask is not None:
            out[det.mask] = (0.5 * out[det.mask] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
        x1, y1, x2, y2 = map(int, det.box_xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{det.label} {det.score:.2f} {format_distance(det, kind)}"
        cv2.putText(out, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out
