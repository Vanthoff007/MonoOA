"""Side-by-side demo frame: detections on the left, depth with sector distances on the right,
and the drone command in the top-left corner."""
import cv2
import numpy as np

from realtime.advisor import FORWARD, SLOW, STOP, Decision

FONT = cv2.FONT_HERSHEY_SIMPLEX
# BGR colours per command: green go, yellow slow, red stop, cyan turn/climb.
_CMD_COLOUR = {FORWARD: (80, 200, 80), SLOW: (0, 220, 255), STOP: (40, 40, 230)}
_TURN_COLOUR = (255, 200, 0)


def colourise_depth(depth: np.ndarray, max_m: float, size_wh: tuple) -> np.ndarray:
    """Near = bright, far = dark (inferno), resized to size_wh for display."""
    d = np.nan_to_num(depth, nan=max_m, posinf=max_m)
    norm = 1.0 - np.clip(d / max_m, 0.0, 1.0)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.resize(img, size_wh, interpolation=cv2.INTER_LINEAR)


def _text(img, s, org, scale, colour, thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


def draw_sectors(panel: np.ndarray, sectors: np.ndarray, ignore_bottom_rows: int) -> None:
    h, w = panel.shape[:2]
    rows, cols = sectors.shape
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    for r in range(rows):
        ignored = r >= rows - ignore_bottom_rows
        for c in range(cols):
            x1, y1, x2, y2 = xs[c], ys[r], xs[c + 1], ys[r + 1]
            if ignored:
                panel[y1:y2, x1:x2] = (panel[y1:y2, x1:x2] * 0.4).astype(np.uint8)
            cv2.rectangle(panel, (x1, y1), (x2 - 1, y2 - 1), (200, 200, 200), 1)
            v = sectors[r, c]
            label = "ground" if ignored else ("clear" if not np.isfinite(v) else f"{v:.1f} m")
            _text(panel, label, (x1 + 6, y2 - 8), 0.5, (255, 255, 255))


def compose(left: np.ndarray, depth: np.ndarray, decision: Decision, command: str,
            max_m: float, fps: float, keep_mask: np.ndarray = None) -> np.ndarray:
    """Return the two panels side by side with the command overlaid top-left.

    Ground pixels (keep_mask False) are tinted green on the depth panel.
    """
    h, w = left.shape[:2]
    right = colourise_depth(depth, max_m, (w, h))
    if keep_mask is not None:
        ground = cv2.resize(keep_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) == 0
        right[ground] = (right[ground] * 0.35 + np.array((0, 90, 0)) * 0.65).astype(np.uint8)
    draw_sectors(right, decision.sectors, decision.ignored_rows)
    out = np.hstack([left, right])
    colour = _CMD_COLOUR.get(command, _TURN_COLOUR)
    cv2.rectangle(out, (0, 0), (min(w, 330), 62), (0, 0, 0), -1)
    _text(out, command, (8, 32), 1.0, colour, 2)
    _text(out, decision.reason, (8, 54), 0.45, (230, 230, 230))
    _text(out, f"{fps:.1f} FPS", (w - 90, 20), 0.55, (0, 255, 255))
    _text(out, "depth (near = bright)", (w + 8, 20), 0.5, (255, 255, 255))
    return out
