"""Read true-depth files: .npy, .pfm, or the lossless .npz written by tools/compress_depth.py."""
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np

NPZ_KEY = "depth"
DEPTH_EXT = {".npy", ".npz", ".pfm"}


def load_array(path) -> np.ndarray:
    """The stored array, with its own shape and type."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return np.load(path, allow_pickle=False)
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if NPZ_KEY not in z:
                raise OSError(f"no '{NPZ_KEY}' array in {path}")
            return z[NPZ_KEY]
    if ext == ".pfm":
        d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if d is None:
            raise OSError(f"could not read depth {path}")
        return d
    raise ValueError(f"unknown depth file type: {path}")


def compressed_or_original(path) -> Path:
    """`path` itself, or its .npz twin when only that one exists."""
    path = Path(path)
    twin = path.with_suffix(".npz")
    return twin if not path.is_file() and twin.is_file() else path


def sha256_as_npy(path) -> str:
    """SHA-256 of the array written as .npy, so .npy and .npz copies of it give the same hash."""
    buf = io.BytesIO()
    np.save(buf, load_array(path))
    return hashlib.sha256(buf.getbuffer()).hexdigest()
