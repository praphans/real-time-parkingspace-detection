"""Single-window parking-space editor and real-time detector.

The application keeps the original project contract: ``python test1.py`` opens
the bundled ``easy1.mp4`` automatically, uses ``yolov8s.pt`` and ``coco.txt``,
and stores compatible parking geometry in the ``freedomtech`` pickle file.
"""

from __future__ import annotations

import pickle
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

from parking_app.core.config import CLASS_NAMES_PATH, DEFAULT_VIDEO, MODEL_PATH, spaces_path
from parking_app.geometry import ParkingGeometry, Point
from parking_app.models import DetectionFrame, ParkingSpace

SPACES_PATH = spaces_path()

BG = "#0b0d10"
SURFACE = "#12161b"
SURFACE_RAISED = "#181e25"
BORDER = "#27303a"
TEXT = "#f3f5f7"
MUTED = "#8c97a4"
ACCENT = "#d7ff65"
ACCENT_DARK = "#22310b"
GREEN = "#64e58d"
RED = "#ff6b6b"
AMBER = "#ffca67"


class ParkingDetector:
    """Adapter around the original YOLOv8 car-counting algorithm."""

    def __init__(self) -> None:
        with CLASS_NAMES_PATH.open("r", encoding="utf-8") as class_file:
            self.class_list = class_file.read().split("\n")
        self.model = YOLO(str(MODEL_PATH))

    def process(self, frame: np.ndarray, spaces: tuple[ParkingSpace, ...]) -> DetectionFrame:
        # Preserve the original model, inference cadence, and car filtering.
        results = cast(Any, self.model.predict(frame, verbose=False))
        boxes = results[0].boxes.data
        rows = boxes.detach().cpu().numpy() if hasattr(boxes, "detach") else np.asarray(boxes)

        car_centers: list[tuple[int, int]] = []
        for row in rows:
            if len(row) < 6:
                continue
            x1, y1, x2, y2 = (int(row[index]) for index in range(4))
            class_id = int(row[5])
            class_name = self.class_list[class_id] if 0 <= class_id < len(self.class_list) else ""
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            if "car" in class_name:
                car_centers.append(center)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 235, 235), 2)

        counter: list[int] = []
        occupied_indices: set[int] = set()
        for index, space in enumerate(spaces):
            polygon = np.asarray(space.polygon, dtype=np.int32)
            is_occupied = False
            cv2.polylines(frame, [polygon], True, (76, 225, 141), 2)
            self._put_label(frame, f"{index + 1}  {space.name}", tuple(polygon[0]), (76, 225, 141))
            for center_x, center_y in car_centers:
                if cv2.pointPolygonTest(polygon, (center_x, center_y), False) >= 0:
                    is_occupied = True
                    cv2.circle(frame, (center_x, center_y), 5, (255, 135, 72), -1)
                    counter.append(center_x)
            if is_occupied:
                occupied_indices.add(index)
                cv2.polylines(frame, [polygon], True, (92, 107, 255), 3)
                self._put_label(frame, f"{index + 1}  OCCUPIED", tuple(polygon[0]), (92, 107, 255))

        occupied = len(counter)
        total = len(spaces)
        available = total - occupied
        rate = (occupied / total * 100.0) if total else 0.0
        cv2.putText(
            frame,
            f"CARS {occupied}   FREE {available}",
            (26, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        return DetectionFrame(
            frame,
            total,
            available,
            occupied,
            rate,
            tuple(sorted(occupied_indices)),
            len(car_centers),
        )

    @staticmethod
    def _put_label(
        frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]
    ) -> None:
        x, y = origin
        baseline = max(20, y - 8)
        cv2.putText(
            frame, text, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 22, 25), 4, cv2.LINE_AA
        )
        cv2.putText(
            frame, text, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA
        )


class ParkingApp:
    """Tkinter dashboard owning video, drawing, persistence, and worker state."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Parking Space Detection")
        self.root.geometry("1280x800")
        self.root.minsize(1020, 680)
        self.root.configure(bg=BG)

        self.capture: cv2.VideoCapture | None = None
        self.video_path: Path | None = None
        self.frame_size = (1920, 1080)
        self.last_image_rect = (0.0, 0.0, 1.0, 1.0)
        self.last_frame: np.ndarray | None = None
        self._image: ImageTk.PhotoImage | None = None

        self.spaces: list[ParkingSpace] = []
        self.selected_index: int | None = None
        self.occupied_indices: set[int] = set()
        self.space_lock = threading.Lock()

        self.drawing = False
        self.draft_points: list[Point] = []
        self.editing = False
        self.edit_action: str | None = None
        self.edit_anchor: Point | None = None
        self.edit_original: np.ndarray | None = None
        self.edit_vertex: int | None = None

        self.detector: ParkingDetector | None = None
        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.frames: queue.Queue[DetectionFrame] = queue.Queue(maxsize=2)
        self.closing = False
        self.poll_job: str | None = None
        self.status_reset_job: str | None = None

        self.header_status = tk.StringVar(value="READY")
        self.video_status = tk.StringVar(value="VIDEO SOURCE  ·  loading")
        self.detection_status = tk.StringVar(value="DETECTION  ·  idle")
        self.mode_status = tk.StringVar(value="Select a space or add a new one")
        self.total_value = tk.StringVar(value="0")
        self.available_value = tk.StringVar(value="0")
        self.occupied_value = tk.StringVar(value="0")
        self.rate_value = tk.StringVar(value="0%")
        self.frame_value = tk.StringVar(value="--")
        self.video_fps_value = tk.StringVar(value="--")

        self._load_spaces()
        self._build_ui()
        self._refresh_space_list()
        self._update_statistics()
        self._load_default_video()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_job = self.root.after(30, self._poll_frames)

    def _build_ui(self) -> None:
        outer = tk.Frame(self.root, bg=BG)
        outer.pack(fill="both", expand=True, padx=24, pady=20)
        outer.rowconfigure(1, weight=1)
        outer.columnconfigure(0, weight=1)

        header = tk.Frame(outer, bg=BG)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 18))
        header.columnconfigure(1, weight=1)
        tk.Label(
            header, text="PARKING SPACE DETECTION", bg=BG, fg=TEXT, font=("Segoe UI", 21, "bold")
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            header,
            text="LOCAL COMPUTER VISION  /  LIVE MONITORING",
            bg=BG,
            fg=MUTED,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))
        status_frame = tk.Frame(header, bg=BG)
        status_frame.grid(row=0, column=1, rowspan=2, sticky="e")
        self._chip(status_frame, self.header_status, ACCENT, ACCENT_DARK).pack(
            side="left", padx=(0, 8)
        )
        self._chip(status_frame, self.video_status, TEXT, SURFACE_RAISED).pack(
            side="left", padx=(0, 8)
        )
        self._chip(status_frame, self.detection_status, TEXT, SURFACE_RAISED).pack(side="left")

        workspace = tk.Frame(outer, bg=BG)
        workspace.grid(row=1, column=0, sticky="nsew")
        workspace.rowconfigure(0, weight=1)
        workspace.columnconfigure(0, weight=1)
        workspace.columnconfigure(1, weight=0, minsize=320)

        preview_card = tk.Frame(
            workspace, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER
        )
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        preview_card.rowconfigure(1, weight=1)
        preview_card.columnconfigure(0, weight=1)
        preview_header = tk.Frame(preview_card, bg=SURFACE)
        preview_header.grid(row=0, column=0, sticky="ew", padx=18, pady=(15, 12))
        tk.Label(
            preview_header,
            text="LIVE VIDEO PREVIEW",
            bg=SURFACE,
            fg=TEXT,
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")
        tk.Label(
            preview_header,
            textvariable=self.mode_status,
            bg=SURFACE,
            fg=MUTED,
            font=("Segoe UI", 9),
        ).pack(side="right")
        self.preview = tk.Canvas(
            preview_card, bg="#080a0d", highlightthickness=0, cursor="crosshair"
        )
        self.preview.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.preview.bind("<ButtonPress-1>", self._on_mouse_press)
        self.preview.bind("<B1-Motion>", self._on_mouse_drag)
        self.preview.bind("<ButtonRelease-1>", self._on_mouse_release)
        self.preview.bind("<Double-Button-1>", self._finish_drawing)
        self.preview.bind("<Configure>", self._on_preview_resize)

        sidebar = tk.Frame(workspace, bg=BG)
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.rowconfigure(2, weight=1)
        sidebar.columnconfigure(0, weight=1)
        self._build_stats(sidebar)
        self._build_space_list(sidebar)
        self._build_details(sidebar)

        controls = tk.Frame(outer, bg=BG)
        controls.grid(row=2, column=0, sticky="ew", pady=(18, 0))
        for column in range(5):
            controls.columnconfigure(column, weight=1, uniform="control")
        self.add_button = self._button(controls, "ADD SPACE", self.begin_drawing, primary=True)
        self.add_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.edit_button = self._button(controls, "EDIT SELECTED", self.toggle_edit)
        self.edit_button.grid(row=0, column=1, sticky="ew", padx=6)
        self.delete_button = self._button(controls, "DELETE", self.delete_selected)
        self.delete_button.grid(row=0, column=2, sticky="ew", padx=6)
        self.save_button = self._button(controls, "SAVE SPACES", self.save_spaces)
        self.save_button.grid(row=0, column=3, sticky="ew", padx=6)
        self.reset_button = self._button(controls, "RESET", self.reset_spaces)
        self.reset_button.grid(row=0, column=4, sticky="ew", padx=(6, 0))

        detection_controls = tk.Frame(outer, bg=BG)
        detection_controls.grid(row=3, column=0, sticky="ew", pady=(9, 0))
        for column in range(4):
            detection_controls.columnconfigure(column, weight=1, uniform="detection-control")
        self.start_button = self._button(
            detection_controls, "START DETECTION", self.start_detection, primary=True
        )
        self.start_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.stop_button = self._button(detection_controls, "STOP", self.stop_detection)
        self.stop_button.grid(row=0, column=1, sticky="ew", padx=6)
        self.resume_button = self._button(detection_controls, "RESUME", self.resume_detection)
        self.resume_button.grid(row=0, column=2, sticky="ew", padx=6)
        self.restart_button = self._button(detection_controls, "RESTART", self.restart_detection)
        self.restart_button.grid(row=0, column=3, sticky="ew", padx=(6, 0))

    def _build_stats(self, parent: tk.Frame) -> None:
        title = tk.Frame(parent, bg=BG)
        title.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        tk.Label(
            title, text="PARKING OVERVIEW", bg=BG, fg=TEXT, font=("Segoe UI", 11, "bold")
        ).pack(side="left")
        tk.Label(title, text="REAL-TIME", bg=BG, fg=ACCENT, font=("Segoe UI", 8, "bold")).pack(
            side="right"
        )
        stats = tk.Frame(parent, bg=BG)
        stats.grid(row=1, column=0, sticky="ew", pady=(0, 16))
        for column in range(2):
            stats.columnconfigure(column, weight=1, uniform="stat")
        self._stat_card(stats, 0, 0, "TOTAL SPACES", self.total_value, TEXT)
        self._stat_card(stats, 0, 1, "AVAILABLE", self.available_value, GREEN)
        self._stat_card(stats, 1, 0, "OCCUPIED", self.occupied_value, RED)
        self._stat_card(stats, 1, 1, "OCCUPANCY", self.rate_value, AMBER)

    def _build_space_list(self, parent: tk.Frame) -> None:
        card = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.grid(row=2, column=0, sticky="nsew", pady=(0, 16))
        card.rowconfigure(1, weight=1)
        card.columnconfigure(0, weight=1)
        tk.Label(
            card, text="PARKING SPACES", bg=SURFACE, fg=TEXT, font=("Segoe UI", 10, "bold")
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(13, 8))
        self.space_list = tk.Listbox(
            card,
            bg=SURFACE,
            fg=TEXT,
            selectbackground=ACCENT_DARK,
            selectforeground=ACCENT,
            highlightthickness=0,
            bd=0,
            activestyle="none",
            font=("Segoe UI", 10),
            height=7,
        )
        self.space_list.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 10))
        self.space_list.bind("<<ListboxSelect>>", self._on_list_select)

    def _build_details(self, parent: tk.Frame) -> None:
        details = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        details.grid(row=3, column=0, sticky="ew")
        tk.Label(
            details, text="SYSTEM DETAILS", bg=SURFACE, fg=TEXT, font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", padx=14, pady=(13, 9))
        self._detail_row(details, "VIDEO", self.video_status)
        self._detail_row(details, "FRAME SIZE", self.frame_value)
        self._detail_row(details, "SOURCE FPS", self.video_fps_value)
        tk.Label(
            details,
            text="Use ADD SPACE and drag around a parking bay. Click a space to select it.",
            bg=SURFACE,
            fg=MUTED,
            justify="left",
            wraplength=280,
            font=("Segoe UI", 8),
        ).pack(anchor="w", padx=14, pady=(10, 13))

    @staticmethod
    def _chip(parent: tk.Frame, text: tk.StringVar, foreground: str, background: str) -> tk.Label:
        return tk.Label(
            parent,
            textvariable=text,
            bg=background,
            fg=foreground,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=6,
        )

    @staticmethod
    def _stat_card(
        parent: tk.Frame, row: int, column: int, caption: str, value: tk.StringVar, color: str
    ) -> None:
        card = tk.Frame(parent, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.grid(row=row, column=column, sticky="ew", padx=3, pady=3)
        tk.Label(card, text=caption, bg=SURFACE, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(
            anchor="w", padx=12, pady=(11, 2)
        )
        tk.Label(
            card, textvariable=value, bg=SURFACE, fg=color, font=("Segoe UI", 22, "bold")
        ).pack(anchor="w", padx=12, pady=(0, 10))

    @staticmethod
    def _detail_row(parent: tk.Frame, caption: str, value: tk.StringVar) -> None:
        row = tk.Frame(parent, bg=SURFACE)
        row.pack(fill="x", padx=14, pady=2)
        tk.Label(row, text=caption, bg=SURFACE, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(
            side="left"
        )
        tk.Label(row, textvariable=value, bg=SURFACE, fg=TEXT, font=("Segoe UI", 8)).pack(
            side="right"
        )

    @staticmethod
    def _button(parent: tk.Frame, text: str, command: Any, *, primary: bool = False) -> tk.Button:
        background = ACCENT if primary else SURFACE_RAISED
        foreground = "#0e1309" if primary else TEXT
        active_background = "#efffb9" if primary else "#242c35"
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=background,
            fg=foreground,
            activebackground=active_background,
            activeforeground=foreground,
            disabledforeground="#59636e",
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=11,
            cursor="hand2",
        )

    def _load_spaces(self) -> None:
        if not SPACES_PATH.is_file():
            return
        try:
            with SPACES_PATH.open("rb") as spaces_file:
                data = pickle.load(spaces_file)
            polygons = data.get("polylines", [])
            names = data.get("area_names", [])
            for index, polygon in enumerate(polygons):
                points = np.asarray(polygon, dtype=np.int32).reshape(-1, 2)
                if len(points) >= 3:
                    name = (
                        str(names[index])
                        if index < len(names) and str(names[index]).strip()
                        else f"Space {index + 1}"
                    )
                    self.spaces.append(ParkingSpace(name=name, polygon=points))
        except (OSError, ValueError, TypeError, pickle.PickleError):
            self.spaces.clear()

    def _load_default_video(self) -> None:
        self._release_capture()
        self.video_path = DEFAULT_VIDEO
        self.capture = cv2.VideoCapture(str(DEFAULT_VIDEO))
        if not self.capture.isOpened():
            self.video_status.set("VIDEO SOURCE  ·  unavailable")
            self.header_status.set("VIDEO ERROR")
            self.mode_status.set("Could not open easy1.mp4")
            self.capture.release()
            self.capture = None
            self._update_control_states()
            return
        self.frame_size = (
            int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        fps = self.capture.get(cv2.CAP_PROP_FPS) or 0.0
        self.video_fps_value.set(f"{fps:.2f}")
        self.frame_value.set(f"{self.frame_size[0]} x {self.frame_size[1]}")
        self.video_status.set(f"VIDEO  ·  {DEFAULT_VIDEO.name}")
        self.header_status.set("READY")
        self._show_preview_frame()
        self._update_control_states()

    def _show_preview_frame(self) -> None:
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return
        self.frame_size = (frame.shape[1], frame.shape[0])
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        preview = frame.copy()
        self._draw_space_overlays(preview)
        self._draw_frame(preview)

    def _draw_space_overlays(self, frame: np.ndarray) -> None:
        with self.space_lock:
            spaces = tuple(self.spaces)
            selected_index = self.selected_index
        for index, space in enumerate(spaces):
            polygon = np.asarray(space.polygon, dtype=np.int32)
            color = (95, 255, 140) if index not in self.occupied_indices else (90, 105, 255)
            if index == selected_index:
                color = (105, 232, 255)
            cv2.polylines(frame, [polygon], True, color, 2)
            cv2.putText(
                frame,
                f"{index + 1}  {space.name}",
                tuple(polygon[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
                cv2.LINE_AA,
            )

    def _draw_frame(self, frame: np.ndarray) -> None:
        self.last_frame = frame.copy()
        canvas_width = max(1, self.preview.winfo_width())
        canvas_height = max(1, self.preview.winfo_height())
        frame_height, frame_width = frame.shape[:2]
        scale = min(canvas_width / frame_width, canvas_height / frame_height)
        shown_width = max(1, int(frame_width * scale))
        shown_height = max(1, int(frame_height * scale))
        displayed = cv2.resize(frame, (shown_width, shown_height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(displayed, cv2.COLOR_BGR2RGB)
        self._image = ImageTk.PhotoImage(Image.fromarray(rgb))
        offset_x = (canvas_width - shown_width) / 2
        offset_y = (canvas_height - shown_height) / 2
        self.last_image_rect = (offset_x, offset_y, shown_width, shown_height)
        self.frame_size = (frame_width, frame_height)
        self.preview.delete("all")
        self.preview.create_image(offset_x, offset_y, image=self._image, anchor="nw")
        self._draw_edit_overlays()

    def _draw_edit_overlays(self) -> None:
        rect = self.last_image_rect
        if self.draft_points:
            mapped = [
                ParkingGeometry.frame_to_canvas(point, frame_size=self.frame_size, image_rect=rect)
                for point in self.draft_points
            ]
            self.preview.create_line(
                *[coordinate for point in mapped for coordinate in point],
                fill=AMBER,
                width=2,
                tags="drawing",
            )
            for x, y in mapped:
                self.preview.create_oval(
                    x - 4, y - 4, x + 4, y + 4, fill=AMBER, outline="", tags="drawing"
                )

        with self.space_lock:
            selected_index = self.selected_index
            selected = (
                self.spaces[selected_index]
                if selected_index is not None and selected_index < len(self.spaces)
                else None
            )
        if selected is None or not self.editing:
            return
        mapped = [
            ParkingGeometry.frame_to_canvas(
                tuple(point), frame_size=self.frame_size, image_rect=rect
            )
            for point in selected.polygon.tolist()
        ]
        self.preview.create_line(
            *[coordinate for point in mapped for coordinate in point],
            fill=ACCENT,
            width=3,
            tags="editing",
        )
        step = max(1, len(mapped) // 16)
        for x, y in mapped[::step]:
            self.preview.create_oval(
                x - 4, y - 4, x + 4, y + 4, fill=ACCENT, outline="#0c1115", tags="editing"
            )

    def _on_preview_resize(self, _event: tk.Event) -> None:
        if self.last_frame is not None:
            frame = self.last_frame.copy()
            self.root.after_idle(lambda: self._draw_frame(frame))

    def _event_to_frame(self, event: tk.Event) -> Point | None:
        return ParkingGeometry.canvas_to_frame(
            (event.x, event.y), frame_size=self.frame_size, image_rect=self.last_image_rect
        )

    def _on_mouse_press(self, event: tk.Event) -> None:
        point = self._event_to_frame(event)
        if point is None:
            return
        if self.drawing:
            self.draft_points = [point]
            return
        if self.editing:
            self._start_edit(point)
            return
        self.selected_index = self._hit_test(point)
        self._refresh_space_list()
        self._redraw_last()

    def _on_mouse_drag(self, event: tk.Event) -> None:
        point = self._event_to_frame(event)
        if point is None:
            return
        if self.drawing:
            if (
                not self.draft_points
                or abs(point[0] - self.draft_points[-1][0])
                + abs(point[1] - self.draft_points[-1][1])
                >= 3
            ):
                self.draft_points.append(point)
                self._redraw_last()
            return
        if (
            self.editing
            and self.edit_action
            and self.edit_anchor is not None
            and self.selected_index is not None
        ):
            self._apply_edit(point)

    def _on_mouse_release(self, _event: tk.Event) -> None:
        if self.drawing:
            if len(self.draft_points) >= 3:
                self._commit_draft()
            else:
                self.mode_status.set("Keep dragging to outline a complete space")
        self.edit_action = None
        self.edit_anchor = None
        self.edit_original = None
        self.edit_vertex = None

    def _finish_drawing(self, _event: tk.Event | None = None) -> None:
        if self.drawing and len(self.draft_points) >= 3:
            self._commit_draft()

    def begin_drawing(self) -> None:
        if self.capture is None:
            messagebox.showinfo(
                "Video unavailable",
                "The automatic video source could not be opened.",
                parent=self.root,
            )
            return
        self._stop_worker(rewind=False)
        self.editing = False
        self.drawing = True
        self.draft_points.clear()
        self.mode_status.set("Drag around a parking bay, then release")
        self.header_status.set("DRAWING")
        self._update_control_states()
        self._redraw_last()

    def _commit_draft(self) -> None:
        points = np.asarray(self.draft_points, dtype=np.int32).reshape(-1, 2)
        if len(points) < 3:
            return
        default_name = f"Space {len(self.spaces) + 1}"
        name = simpledialog.askstring(
            "Name parking space", "Space name:", initialvalue=default_name, parent=self.root
        )
        if name is None:
            self.draft_points.clear()
            self.drawing = False
            self.header_status.set("READY")
            self.mode_status.set("Drawing cancelled")
            self._update_control_states()
            self._redraw_last()
            return
        name = name.strip() or default_name
        with self.space_lock:
            self.spaces.append(ParkingSpace(name=name, polygon=points))
            self.selected_index = len(self.spaces) - 1
        self.draft_points.clear()
        self.drawing = False
        self.header_status.set("READY")
        self.mode_status.set(f"{name} added - click SAVE SPACES to persist")
        self._refresh_space_list()
        self._update_statistics()
        self._update_control_states()
        self._show_preview_frame()

    def _start_edit(self, point: Point) -> None:
        if self.selected_index is None or self.selected_index >= len(self.spaces):
            self.mode_status.set("Select a space before editing")
            return
        polygon = self.spaces[self.selected_index].polygon
        distances = np.sum(
            (polygon.astype(np.int64) - np.asarray(point, dtype=np.int64)) ** 2, axis=1
        )
        nearest = int(np.argmin(distances))
        threshold = max(20, int(min(self.frame_size) * 0.025))
        if int(distances[nearest]) <= threshold * threshold:
            self.edit_action = "vertex"
            self.edit_vertex = nearest
        elif ParkingGeometry.point_in_polygon(point, polygon):
            self.edit_action = "move"
        else:
            self.selected_index = self._hit_test(point)
            self._refresh_space_list()
            return
        self.edit_anchor = point
        self.edit_original = polygon.copy()

    def _apply_edit(self, point: Point) -> None:
        if self.selected_index is None or self.edit_original is None:
            return
        updated = self.edit_original.copy()
        if self.edit_action == "vertex" and self.edit_vertex is not None:
            updated[self.edit_vertex] = point
        elif self.edit_action == "move" and self.edit_anchor is not None:
            delta = np.asarray(point, dtype=np.int32) - np.asarray(self.edit_anchor, dtype=np.int32)
            updated = self.edit_original + delta
            updated[:, 0] = np.clip(updated[:, 0], 0, self.frame_size[0] - 1)
            updated[:, 1] = np.clip(updated[:, 1], 0, self.frame_size[1] - 1)
        with self.space_lock:
            current = self.spaces[self.selected_index]
            self.spaces[self.selected_index] = ParkingSpace(current.name, updated)
        self.mode_status.set("Editing selected space - release to place")
        self._redraw_last()

    def toggle_edit(self) -> None:
        if self.editing:
            self.editing = False
            self.header_status.set("READY")
            self.mode_status.set("Editing finished")
        elif self.selected_index is not None:
            self._stop_worker(rewind=False)
            self.drawing = False
            self.editing = True
            self.header_status.set("EDITING")
            self.mode_status.set("Drag a vertex or drag inside the selected space to move it")
        else:
            messagebox.showinfo(
                "Select a space",
                "Click a parking space first, then choose EDIT SELECTED.",
                parent=self.root,
            )
        self._update_control_states()
        self._redraw_last()

    def _hit_test(self, point: Point) -> int | None:
        with self.space_lock:
            for index in range(len(self.spaces) - 1, -1, -1):
                if ParkingGeometry.point_in_polygon(point, self.spaces[index].polygon):
                    return index
        return None

    def delete_selected(self) -> None:
        if self.selected_index is None:
            return
        self._stop_worker(rewind=False)
        with self.space_lock:
            if self.selected_index < len(self.spaces):
                deleted = self.spaces.pop(self.selected_index).name
            else:
                return
        self.selected_index = (
            min(self.selected_index, len(self.spaces) - 1) if self.spaces else None
        )
        self.editing = False
        self.mode_status.set(f"{deleted} deleted - click SAVE SPACES to persist")
        self._refresh_space_list()
        self._update_statistics()
        self._update_control_states()
        self._show_preview_frame()

    def reset_spaces(self) -> None:
        if not self.spaces or not messagebox.askyesno(
            "Reset parking spaces",
            "Remove all parking spaces and save the empty layout?",
            parent=self.root,
        ):
            return
        self._stop_worker(rewind=False)
        with self.space_lock:
            self.spaces.clear()
        self.selected_index = None
        self.editing = False
        self.save_spaces(show_message=False)
        self.mode_status.set("All parking spaces reset")
        self._refresh_space_list()
        self._update_statistics()
        self._update_control_states()
        self._show_preview_frame()

    def save_spaces(self, *, show_message: bool = True) -> None:
        with self.space_lock:
            polylines = [space.polygon for space in self.spaces]
            area_names = [space.name for space in self.spaces]
            payload = {
                "polylines": polylines,
                "area_names": area_names,
            }
        try:
            with SPACES_PATH.open("wb") as spaces_file:
                pickle.dump(payload, spaces_file)
            self.mode_status.set(f"Saved {len(polylines)} parking spaces")
            if show_message:
                self.header_status.set("SAVED")
                self.status_reset_job = self.root.after(
                    1200, lambda: self.header_status.set("READY") if not self.closing else None
                )
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc), parent=self.root)

    def _on_list_select(self, _event: tk.Event) -> None:
        selection = self.space_list.curselection()
        self.selected_index = int(selection[0]) if selection else None
        if self.selected_index is not None:
            self.mode_status.set(f"Selected {self.spaces[self.selected_index].name}")
        self._redraw_last()
        self._update_control_states()

    def _refresh_space_list(self) -> None:
        if not hasattr(self, "space_list"):
            return
        selected = self.selected_index
        self.space_list.delete(0, tk.END)
        for index, space in enumerate(self.spaces):
            state = "OCCUPIED" if index in self.occupied_indices else "AVAILABLE"
            self.space_list.insert(tk.END, f"  {index + 1:02d}   {space.name:<18} {state}")
        if selected is not None and 0 <= selected < len(self.spaces):
            self.space_list.selection_set(selected)
            self.space_list.activate(selected)

    def _update_statistics(self, *, occupied: int | None = None) -> None:
        total = len(self.spaces)
        occupied_count = occupied if occupied is not None else len(self.occupied_indices)
        available = total - occupied_count
        self.total_value.set(str(total))
        self.occupied_value.set(str(occupied_count))
        self.available_value.set(str(available))
        self.rate_value.set(f"{(occupied_count / total * 100.0) if total else 0:.0f}%")

    def _start_worker(self, *, restart: bool = False) -> None:
        if self.capture is None or not self.spaces or (self.worker and self.worker.is_alive()):
            return
        if self.detector is None:
            try:
                self.detector = ParkingDetector()
            except Exception as exc:  # noqa: BLE001 - surface backend/model errors in the UI
                messagebox.showerror(
                    "Model unavailable",
                    f"Could not load {MODEL_PATH.name}:\n{exc}",
                    parent=self.root,
                )
                self.detection_status.set("DETECTION  ·  model error")
                return
        if restart:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._clear_frame_queue()
        self.stop_event.clear()
        self.worker = threading.Thread(
            target=self._worker_loop, name="parking-detection", daemon=True
        )
        self.worker.start()
        self.header_status.set("LIVE")
        self.detection_status.set("DETECTION  ·  running")
        self.mode_status.set("Detection is processing the video stream")
        self._update_control_states()

    def start_detection(self) -> None:
        if self.drawing or self.editing:
            messagebox.showinfo(
                "Finish editing",
                "Finish drawing or editing before starting detection.",
                parent=self.root,
            )
            return
        self._start_worker()

    def resume_detection(self) -> None:
        self.start_detection()

    def restart_detection(self) -> None:
        self._stop_worker(rewind=False)
        if self.capture is not None:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._show_preview_frame()
        self._start_worker()

    def stop_detection(self) -> None:
        self._stop_worker(rewind=False)
        if self.capture is not None:
            self.header_status.set("READY")
            self.detection_status.set("DETECTION  ·  stopped")
            self.mode_status.set("Detection stopped - use RESUME to continue")
        self._update_control_states()

    def _stop_worker(self, *, rewind: bool = False) -> None:
        self.stop_event.set()
        if self.worker and self.worker.is_alive() and self.worker is not threading.current_thread():
            self.worker.join(timeout=3)
        self.worker = None
        if rewind and self.capture is not None:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _worker_loop(self) -> None:
        assert self.capture is not None and self.detector is not None
        frame_count = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    # Preserve the original looping video behavior.
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                frame_count += 1
                if frame_count % 3 != 0:
                    continue
                with self.space_lock:
                    spaces = tuple(
                        ParkingSpace(item.name, item.polygon.copy()) for item in self.spaces
                    )
                result = self.detector.process(frame, spaces)
                self._publish(result)
        except Exception as exc:  # noqa: BLE001 - model backends vary by platform
            if not self.closing:
                self.root.after(0, self._worker_error, exc)

    def _worker_error(self, error: Exception) -> None:
        self._stop_worker(rewind=False)
        self.header_status.set("DETECTION ERROR")
        self.detection_status.set(f"DETECTION  ·  {type(error).__name__}")
        self.mode_status.set("Detection stopped; check the model and dependencies")
        self._update_control_states()

    def _publish(self, result: DetectionFrame) -> None:
        try:
            self.frames.put_nowait(result)
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frames.put_nowait(result)
            except queue.Full:
                pass

    def _poll_frames(self) -> None:
        latest: DetectionFrame | None = None
        try:
            while True:
                latest = self.frames.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            self.occupied_indices = set(latest.occupied_indices)
            self._update_statistics(occupied=latest.occupied)
            self._refresh_space_list()
            self._draw_frame(latest.frame)
            self.frame_value.set(f"{latest.frame.shape[1]} x {latest.frame.shape[0]}")
        if not self.closing:
            self.poll_job = self.root.after(30, self._poll_frames)

    def _clear_frame_queue(self) -> None:
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                return

    def _redraw_last(self) -> None:
        if self.last_frame is not None:
            self._draw_frame(self.last_frame.copy())

    def _update_control_states(self) -> None:
        if not hasattr(self, "start_button"):
            return
        active = bool(self.worker and self.worker.is_alive())
        has_video = self.capture is not None
        has_spaces = bool(self.spaces)
        self.add_button.configure(state="normal" if has_video and not active else "disabled")
        self.edit_button.configure(
            state="normal" if self.selected_index is not None and not active else "disabled",
            text="DONE EDITING" if self.editing else "EDIT SELECTED",
        )
        self.delete_button.configure(
            state="normal" if self.selected_index is not None and not active else "disabled"
        )
        self.save_button.configure(state="normal" if not active else "disabled")
        self.reset_button.configure(state="normal" if self.spaces and not active else "disabled")
        self.start_button.configure(
            state="normal"
            if has_video and has_spaces and not active and not self.drawing and not self.editing
            else "disabled"
        )
        self.stop_button.configure(state="normal" if active else "disabled")
        self.resume_button.configure(
            state="normal"
            if has_video and has_spaces and not active and not self.drawing and not self.editing
            else "disabled"
        )
        self.restart_button.configure(
            state="normal"
            if has_video and has_spaces and not active and not self.drawing and not self.editing
            else "disabled"
        )

    def _release_capture(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def close(self) -> None:
        self.closing = True
        for job in (self.poll_job, self.status_reset_job):
            if job is not None:
                try:
                    self.root.after_cancel(job)
                except tk.TclError:
                    pass
        self._stop_worker(rewind=False)
        self._release_capture()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    ParkingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
