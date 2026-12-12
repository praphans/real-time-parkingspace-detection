"""Application startup boundary."""

from __future__ import annotations


def main() -> None:
    """Create and run the existing Tkinter dashboard."""
    # The dashboard remains in test1.py for source compatibility while the
    # standardized entry point is kept independent of UI implementation.
    import tkinter as tk

    from test1 import ParkingApp

    root = tk.Tk()
    ParkingApp(root)
    root.mainloop()
