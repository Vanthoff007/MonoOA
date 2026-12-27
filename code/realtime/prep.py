"""Per-frame pre-processing for the exported models. Pure numpy/OpenCV, no torch."""
import cv2
import numpy as np

# ImageNet statistics used by Depth Anything V2 and RF-DETR (RGB order).
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def check_frame(frame_bgr: np.ndarray) -> None:
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        shape = None if frame_bgr is None else frame_bgr.shape
        raise ValueError(f"expected an HxWx3 BGR frame, got {shape}")


def _out(out, shape) -> np.ndarray:
    if out is None:
        return np.empty(shape, np.float32)
    if out.shape != shape or out.dtype != np.float32:
        raise ValueError(f"output buffer must be float32 {shape}, got {out.dtype} {out.shape}")
    return out


def yolox_input(frame_bgr: np.ndarray, size: int, pad_value: int = 114,
                out: np.ndarray = None) -> tuple[np.ndarray, float]:
    """Letterbox into a size x size canvas, top-left aligned, BGR, 0..255 (as YOLOX expects).

    Writes into `out` (1x3xSxS float32, e.g. a pinned engine buffer) if given.
    Returns (that array, ratio). Divide model boxes by ratio to get frame pixels.
    """
    check_frame(frame_bgr)
    h, w = frame_bgr.shape[:2]
    ratio = min(size / h, size / w)
    nh, nw = int(h * ratio), int(w * ratio)
    blob = _out(out, (1, 3, size, size))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    for c, plane in enumerate(cv2.split(resized)):
        blob[0, c].fill(pad_value)
        blob[0, c, :nh, :nw] = plane
    return blob, ratio


def _normalise_into(x: np.ndarray, resized_bgr: np.ndarray) -> None:
    """BGR 0..255 image into a 1x3xHxW buffer: RGB planes, ImageNet mean and std."""
    b, g, r = cv2.split(resized_bgr)
    for c, plane in enumerate((r, g, b)):
        scale = float(1.0 / (255.0 * _STD[c]))
        cv2.addWeighted(plane, scale, plane, 0.0, float(-_MEAN[c] / _STD[c]),
                        dst=x[0, c], dtype=cv2.CV_32F)


def midas_input(frame_bgr: np.ndarray, height: int, width: int, out: np.ndarray = None) -> np.ndarray:
    """Squash to height x width, BGR->RGB, 0..1 (this MiDaS export normalises inside the model)."""
    check_frame(frame_bgr)
    x = _out(out, (1, 3, height, width))
    planes = cv2.split(cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_CUBIC))
    for c, plane in enumerate(planes[::-1]):
        cv2.multiply(plane, 1.0, dst=x[0, c], scale=1.0 / 255.0, dtype=cv2.CV_32F)
    return x


def dav2_input(frame_bgr: np.ndarray, height: int, width: int, out: np.ndarray = None) -> np.ndarray:
    """Resize to the engine's fixed height x width, BGR->RGB, ImageNet-normalise.

    Upstream resizes with INTER_CUBIC to a multiple of 14 that keeps the aspect ratio;
    here the size is fixed by the static engine, so pick height/width with the frame's ratio.
    Writes into `out` (1x3xHxW float32) if given and returns it. OpenCV does the per-channel
    scale and offset straight into the planar buffer (about 15x faster than numpy here).
    """
    check_frame(frame_bgr)
    if height % 14 or width % 14:
        raise ValueError(f"Depth Anything V2 needs sizes that are multiples of 14, got {height}x{width}")
    x = _out(out, (1, 3, height, width))
    _normalise_into(x, cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_CUBIC))
    return x


def rfdetr_input(frame_bgr: np.ndarray, size: int, out: np.ndarray = None) -> np.ndarray:
    """Squash to size x size (no padding), BGR->RGB, ImageNet-normalise, as RF-DETR expects."""
    check_frame(frame_bgr)
    x = _out(out, (1, 3, size, size))
    _normalise_into(x, cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_LINEAR))
    return x
