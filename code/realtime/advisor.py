"""Turn a forward-view metric depth map (and person boxes) into one drone command per frame.

The image is split into a grid of sectors. Each sector's distance is a low percentile of the
depth inside it (nearest-surface estimate, as for objects). The centre sector is the flight path.
Ground pixels are removed first with a fitted ground plane (realtime/ground.py), passed in as
`keep_mask`; without one, the bottom rows are ignored instead (a level camera sees ground there).

Commands: FORWARD, SLOW, LEFT, RIGHT, UP, STOP. Advice only: nothing here talks to a vehicle.
"""
from dataclasses import dataclass

import numpy as np

FORWARD, SLOW, LEFT, RIGHT, UP, STOP = "FORWARD", "SLOW", "LEFT", "RIGHT", "UP", "STOP"


@dataclass(frozen=True)
class AdvisorConfig:
    rows: int = 3
    cols: int = 3
    ignore_bottom_rows: int = 1
    percentile: float = 5.0
    slow_m: float = 20.0
    stop_m: float = 10.0
    clear_m: float = 20.0
    person_stop_m: float = 15.0
    hold_frames: int = 3
    min_cell_fraction: float = 0.01   # a sector needs this share of obstacle pixels to count
    stats_stride: int = 2             # use every n-th pixel per axis for sector statistics
    distance_margin: float = 1.0      # thresholds are multiplied by this (depth reads too far)

    @classmethod
    def from_dict(cls, d: dict) -> "AdvisorConfig":
        cfg = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        if cfg.rows < 2 or cfg.cols < 3 or cfg.cols % 2 == 0:
            raise ValueError("advisor grid needs at least 2 rows and an odd number (>= 3) of columns")
        if not 0 <= cfg.ignore_bottom_rows < cfg.rows - 1:
            raise ValueError("ignore_bottom_rows must leave at least two rows")
        if not 0 < cfg.stop_m <= cfg.slow_m:
            raise ValueError("need 0 < stop_m <= slow_m")
        if cfg.distance_margin < 1.0:
            raise ValueError("distance_margin below 1 would make the advisor less cautious")
        return cfg


@dataclass(frozen=True)
class Decision:
    command: str
    reason: str
    ahead_m: float          # distance in the flight-path sector
    sectors: np.ndarray     # rows x cols distances in metres (nan = no valid pixels)
    ignored_rows: int = 0   # bottom rows skipped as ground (0 when a ground mask was used)


def sector_distances(depth: np.ndarray, rows: int, cols: int, percentile: float,
                     min_fraction: float = 0.0) -> np.ndarray:
    """Low-percentile depth per grid cell; nan where a cell has too few finite, positive pixels."""
    if depth.ndim != 2:
        raise ValueError("depth must be 2-D")
    h, w = depth.shape
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    out = np.full((rows, cols), np.nan, dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            cell = depth[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            vals = cell[np.isfinite(cell) & (cell > 0)]
            if vals.size and vals.size >= min_fraction * cell.size:
                out[r, c] = np.percentile(vals, percentile)
    return out


def _min(a: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    return float(a.min()) if a.size else float("inf")


def decide(depth: np.ndarray, cfg: AdvisorConfig, people_ahead_m: list = (),
           keep_mask: np.ndarray = None) -> Decision:
    """One command from the depth map and the distances of people inside the flight path.

    keep_mask: True for pixels above the ground. When given, all rows are used.
    """
    ignored = cfg.ignore_bottom_rows
    if keep_mask is not None:
        if keep_mask.shape != depth.shape:
            raise ValueError("keep_mask must match depth")
        depth = np.where(keep_mask, depth, np.nan)
        ignored = 0
    if cfg.stats_stride > 1:
        depth = depth[:: cfg.stats_stride, :: cfg.stats_stride]
    s = sector_distances(depth, cfg.rows, cfg.cols, cfg.percentile, cfg.min_cell_fraction)
    used = s[: cfg.rows - ignored]                     # rows that are not ground
    mid_c = cfg.cols // 2
    ahead = _min(used[1:, mid_c])                      # centre column below the top row
    near_person = min(people_ahead_m, default=float("inf"))
    m = cfg.distance_margin          # distances shown are as measured; thresholds grow by m

    blocked_by = None
    if near_person < cfg.person_stop_m * m:
        blocked_by = f"person {near_person:.1f} m"
    elif ahead < cfg.stop_m * m:
        blocked_by = f"obstacle {ahead:.1f} m"
    if blocked_by is None:
        if ahead < cfg.slow_m * m:
            return Decision(SLOW, f"obstacle {ahead:.1f} m ahead", ahead, s, ignored)
        return Decision(FORWARD, "path clear", ahead, s, ignored)

    options = {
        LEFT: _min(used[1:, :mid_c]),
        RIGHT: _min(used[1:, mid_c + 1:]),
        UP: _min(used[0, :]),
    }
    best = max(options, key=options.get)
    if options[best] >= cfg.clear_m * m:
        return Decision(best, f"{blocked_by}; {best.lower()} clear {options[best]:.1f} m",
                        ahead, s, ignored)
    return Decision(STOP, f"{blocked_by}; no clear side", ahead, s, ignored)


def no_depth(cfg: AdvisorConfig, reason: str) -> Decision:
    """STOP: without usable depth nothing is known to be clear."""
    return Decision(STOP, f"no depth: {reason}", float("nan"),
                    np.full((cfg.rows, cfg.cols), np.nan, np.float32))


class CommandFilter:
    """Change the shown command only after it is proposed `hold` frames in a row (no flicker).

    STOP is safety-first and is applied at once.
    """

    def __init__(self, hold: int):
        self.hold = max(1, int(hold))
        self.current = None
        self._cand, self._count = None, 0

    def __call__(self, command: str) -> str:
        if self.current is None or command == STOP:
            self.current, self._cand, self._count = command, None, 0
            return self.current
        if command == self.current:
            self._cand, self._count = None, 0
            return self.current
        if command == self._cand:
            self._count += 1
        else:
            self._cand, self._count = command, 1
        if self._count >= self.hold:
            self.current, self._cand, self._count = command, None, 0
        return self.current
