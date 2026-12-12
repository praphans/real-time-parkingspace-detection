from __future__ import annotations

from parking_geometry import ParkingGeometry


def test_canvas_frame_mapping_round_trips_after_resize() -> None:
    frame_size = (1920, 1080)
    image_rect = (20.0, 40.0, 960.0, 540.0)
    source_point = (640, 720)

    canvas_point = ParkingGeometry.frame_to_canvas(
        source_point,
        frame_size=frame_size,
        image_rect=image_rect,
    )

    assert (
        ParkingGeometry.canvas_to_frame(
            canvas_point,
            frame_size=frame_size,
            image_rect=image_rect,
        )
        == source_point
    )


def test_canvas_click_in_letterbox_bar_is_rejected() -> None:
    assert (
        ParkingGeometry.canvas_to_frame(
            (5, 100),
            frame_size=(1920, 1080),
            image_rect=(20.0, 40.0, 960.0, 540.0),
        )
        is None
    )


def test_polygon_edges_are_inside_for_selection() -> None:
    polygon = ((0, 0), (100, 0), (100, 100), (0, 100))

    assert ParkingGeometry.point_in_polygon((50, 50), polygon)
    assert ParkingGeometry.point_in_polygon((0, 50), polygon)
    assert not ParkingGeometry.point_in_polygon((150, 50), polygon)
