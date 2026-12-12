"""Backward-compatible geometry imports."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from parking_app.geometry import ImageRect, ParkingGeometry, Point

__all__ = ["ImageRect", "ParkingGeometry", "Point"]
