"""Geometry helpers for parking-space drawing and canvas coordinate mapping."""

from __future__ import annotations

from typing import TypeAlias


Point: TypeAlias = tuple[int, int]
ImageRect: TypeAlias = tuple[float, float, float, float]


class ParkingGeometry:
    """Keep source-frame geometry independent from the resizable Tk canvas."""

    @staticmethod
    def canvas_to_frame(
        point: tuple[float, float],
        *,
        frame_size: tuple[int, int],
        image_rect: ImageRect,
    ) -> Point | None:
        x, y = point
        offset_x, offset_y, shown_width, shown_height = image_rect
        frame_width, frame_height = frame_size
        if shown_width <= 0 or shown_height <= 0 or frame_width <= 0 or frame_height <= 0:
            return None

        relative_x, relative_y = x - offset_x, y - offset_y
        if not (0 <= relative_x < shown_width and 0 <= relative_y < shown_height):
            return None

        frame_x = min(frame_width - 1, int(relative_x * frame_width / shown_width))
        frame_y = min(frame_height - 1, int(relative_y * frame_height / shown_height))
        return frame_x, frame_y

    @staticmethod
    def frame_to_canvas(
        point: Point,
        *,
        frame_size: tuple[int, int],
        image_rect: ImageRect,
    ) -> tuple[float, float]:
        offset_x, offset_y, shown_width, shown_height = image_rect
        frame_width, frame_height = frame_size
        if frame_width <= 0 or frame_height <= 0:
            return offset_x, offset_y
        return (
            offset_x + point[0] * shown_width / frame_width,
            offset_y + point[1] * shown_height / frame_height,
        )

    @staticmethod
    def point_in_polygon(point: Point, polygon: object) -> bool:
        """Return whether a source-frame point is inside or on a polygon edge."""
        import cv2
        import numpy as np

        points = np.asarray(polygon, dtype=np.int32)
        return len(points) >= 3 and cv2.pointPolygonTest(points, point, False) >= 0

