"""Centralized paths and runtime configuration."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def application_root() -> Path:
    """Return the source or PyInstaller bundle root."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = application_root()
DEFAULT_VIDEO = PROJECT_ROOT / "easy1.mp4"
MODEL_PATH = PROJECT_ROOT / "yolov8s.pt"
CLASS_NAMES_PATH = PROJECT_ROOT / "coco.txt"


def spaces_path() -> Path:
    """Return the writable parking-layout path for the current runtime."""
    if getattr(sys, "frozen", False):
        user_data = Path.home() / "AppData" / "Local" / "ParkingSpaceDetection"
        user_data.mkdir(parents=True, exist_ok=True)
        writable_path = user_data / "freedomtech"
        bundled_path = PROJECT_ROOT / "freedomtech"
        if not writable_path.exists() and bundled_path.exists():
            shutil.copy2(bundled_path, writable_path)
        return writable_path
    return PROJECT_ROOT / "freedomtech"
