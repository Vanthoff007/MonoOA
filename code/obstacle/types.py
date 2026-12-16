"""Plain data types shared by the pipeline stages."""
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One detected object in original-image pixel coordinates."""

    box_xyxy: tuple[float, float, float, float]
    score: float
    class_id: int
    label: str
    mask: Optional[np.ndarray] = field(default=None, compare=False, repr=False)
    distance: Optional[float] = None

    def with_mask(self, mask: np.ndarray) -> "Detection":
        return replace(self, mask=mask)

    def with_distance(self, distance: Optional[float]) -> "Detection":
        return replace(self, distance=distance)


@dataclass(frozen=True)
class DepthResult:
    """Depth map at original image size.

    kind == "metric": values are metres, smaller is closer.
    kind == "inverse_relative": unitless inverse depth, larger is closer.
    """

    depth: np.ndarray
    kind: str
