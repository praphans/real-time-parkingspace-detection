"""Build a Windows standalone executable with PyInstaller."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
WORK = ROOT / "build"
ENTRY_POINT = ROOT / "main.py"
ASSETS = ("easy1.mp4", "yolov8s.pt", "coco.txt", "freedomtech")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--onefile", action="store_true", help="create one executable file")
    mode.add_argument("--onedir", action="store_true", help="create a directory distribution")
    return parser.parse_args()


def validate() -> None:
    missing = [name for name in ASSETS if not (ROOT / name).exists()]
    if missing:
        raise FileNotFoundError(f"Required runtime assets are missing: {', '.join(missing)}")
    if not ENTRY_POINT.is_file():
        raise FileNotFoundError(f"Entry point is missing: {ENTRY_POINT}")
    probe = subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--version"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        raise RuntimeError("PyInstaller is not installed. Install requirements-dev.txt first.")


def build(*, onefile: bool) -> Path:
    validate()
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        "ParkingSpaceDetection",
        "--paths",
        str(ROOT / "src"),
    ]
    for asset in ASSETS:
        command.extend(["--add-data", f"{ROOT / asset};."])
    command.extend(["--onefile" if onefile else "--onedir", str(ENTRY_POINT)])
    subprocess.run(command, cwd=ROOT, check=True)
    executable = (
        DIST / "ParkingSpaceDetection.exe"
        if onefile
        else DIST / "ParkingSpaceDetection" / "ParkingSpaceDetection.exe"
    )
    if not executable.is_file():
        raise RuntimeError(f"Build completed but executable was not found at {executable}")
    return executable


if __name__ == "__main__":
    options = parse_args()
    try:
        output = build(onefile=options.onefile)
    except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Build failed: {error}") from error
    print(f"Built executable: {output}")
