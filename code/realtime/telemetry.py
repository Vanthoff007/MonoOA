"""Flight height and camera pitch per frame: one fixed value, or a CSV with one row per frame.

CSV columns: height_m (above the ground, e.g. barometer height zeroed at take-off) and, optionally,
pitch_down_deg (how far the camera looks below the horizon; 0 for a level gimbal).
"""
import csv
import math
from typing import NamedTuple, Optional


class FlightState(NamedTuple):
    height_m: float                 # nan = unknown, which means no depth
    pitch_down_deg: float = 0.0


UNKNOWN = FlightState(math.nan)


class Telemetry:
    def __init__(self, height_m: Optional[float] = None, pitch_down_deg: float = 0.0, csv_path=None):
        if (height_m is None) == (csv_path is None):
            raise ValueError("give either a fixed height or a telemetry file")
        self.fixed = None if csv_path else FlightState(float(height_m), float(pitch_down_deg))
        self.rows = self._read(csv_path) if csv_path else []

    @staticmethod
    def _read(path) -> list:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if "height_m" not in (reader.fieldnames or []):
                raise ValueError(f"{path}: needs a height_m column")
            rows = [FlightState(float(r["height_m"] or "nan"), float(r.get("pitch_down_deg") or 0.0))
                    for r in reader]
        if not rows:
            raise ValueError(f"{path}: no rows")
        return rows

    def __getitem__(self, frame: int) -> FlightState:
        """State for a frame; unknown past the end of the file (never an old height)."""
        if self.fixed is not None:
            return self.fixed
        return self.rows[frame] if 0 <= frame < len(self.rows) else UNKNOWN
