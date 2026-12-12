"""Application data models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParkingSpace:
    """A named parking-space polygon in source-frame coordinates."""

    name: str
    polygon: np.ndarray


@dataclass(frozen=True)
class DetectionFrame:
    """A processed frame and its parking occupancy statistics."""

    frame: np.ndarray
    total: int
    available: int
    occupied: int
    occupancy_rate: float
    occupied_indices: tuple[int, ...]
    car_count: int
