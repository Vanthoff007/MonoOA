"""Image pre-processing helpers. Pure numpy/OpenCV."""
import cv2
import numpy as np


def letterbox(image_bgr: np.ndarray, size: int, pad_value: int = 114) -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio into a size x size canvas (top-left aligned, as YOLOX does).

    Returns the CHW float32 tensor data and the scale ratio used.
    """
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got shape {image_bgr.shape}")
    h, w = image_bgr.shape[:2]
    ratio = min(size / h, size / w)
    nh, nw = int(h * ratio), int(w * ratio)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32), ratio


def load_image(path: str) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return image
