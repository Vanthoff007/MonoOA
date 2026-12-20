"""Depth and distance metrics. Pure numpy."""
import numpy as np

EPS = 1e-6


def depth_errors(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Standard monocular depth errors over matching 1-D arrays of positive depths (metres)."""
    if pred.shape != gt.shape or pred.ndim != 1:
        raise ValueError("pred and gt must be 1-D arrays of the same length")
    if pred.size == 0:
        raise ValueError("no valid pixels")
    pred = np.maximum(pred, EPS)
    ratio = np.maximum(pred / gt, gt / pred)
    return {
        "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
        "rmse": float(np.sqrt(np.mean((pred - gt) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "n": int(pred.size),
    }


def align_inverse_depth(pred_inv: np.ndarray, gt_depth: np.ndarray) -> tuple[float, float]:
    """Least-squares scale s and shift t so that s * pred_inv + t matches 1 / gt_depth.

    This is the usual way to score relative (affine-invariant inverse) depth such as MiDaS.
    It uses the ground truth, so it is an upper bound: not possible on the drone.
    """
    target = 1.0 / gt_depth
    a = np.stack([pred_inv, np.ones_like(pred_inv)], axis=1)
    (s, t), *_ = np.linalg.lstsq(a.astype(np.float64), target.astype(np.float64), rcond=None)
    return float(s), float(t)


def inverse_to_depth(pred_inv: np.ndarray, s: float, t: float, max_depth: float) -> np.ndarray:
    inv = s * pred_inv + t
    return np.clip(1.0 / np.maximum(inv, 1.0 / max_depth), EPS, max_depth)


def align_metric_depth(pred_depth: np.ndarray, gt_depth: np.ndarray, valid: np.ndarray,
                       max_depth: float) -> np.ndarray:
    """Metric depth map re-scaled the same way as relative depth (scale and shift in inverse depth).

    Used to compare a metric model with MiDaS on equal terms. Upper bound, like MiDaS:
    it uses the ground truth.
    """
    inv = 1.0 / np.maximum(pred_depth, EPS)
    s, t = align_inverse_depth(inv[valid], gt_depth[valid])
    return inverse_to_depth(inv, s, t, max_depth)


def summarise(values: list[dict[str, float]]) -> dict[str, float]:
    """Mean of per-image metrics (each metric averaged over images)."""
    if not values:
        return {"images": 0}
    keys = [k for k in values[0] if k != "n"]
    out = {k: float(np.mean([v[k] for v in values])) for k in keys}
    out["images"] = len(values)
    return out
