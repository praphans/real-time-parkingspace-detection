# Parking Space Detection

YOLOv8s parking-space detection with a single-window Tkinter dashboard. The
application keeps the original local video/model/data contract while combining
space editing and real-time detection in one window.

## Project files

| File                  | Purpose                                                              |
| --------------------- | -------------------------------------------------------------------- |
| `main.py`             | Standard application entry point                                     |
| `test1.py`            | Backward-compatible dashboard module and legacy launcher             |
| `parking_geometry.py` | Canvas/source-frame coordinate mapping and polygon selection helpers |
| `easy1.mp4`           | Automatically loaded video source                                    |
| `yolov8s.pt`          | Local YOLOv8s model                                                  |
| `coco.txt`            | Detection class names                                                |
| `freedomtech`         | Saved parking-space polygons and names                               |

All detection logic is integrated into the single-window `test1.py` dashboard.
There is no separate legacy detection script to run.

## Screenshots

### Automatic monitoring dashboard

![Automatic monitoring dashboard](img-demo.png)

### Install

From the project directory:

```powershell
python -m pip install -r requirements.txt
```

`pickle` is part of Python. The pip package for the `cv2` import is
`opencv-python`.

Python 3.10 or newer with a Tk-enabled installation is recommended.

### Run

The standardized command for the dashboard is:

```powershell
python main.py
```

`python test1.py` remains supported for backward compatibility.

`test1.py` automatically loads `easy1.mp4`, loads existing spaces from
`freedomtech`, and uses `yolov8s.pt` with class names from `coco.txt`.

The application does not require a video-file selection step. To use another
default video, replace `easy1.mp4` or update `DEFAULT_VIDEO` in `test1.py`.

### Dashboard workflow

1. Click **ADD SPACE**, then drag around a parking bay in the video preview.
2. Name the space in the dialog. Repeat for additional spaces.
3. Click a space in the preview or list to select it. **EDIT SELECTED** lets
   you drag a vertex or move the whole polygon. **DELETE** removes it.
4. Click **SAVE SPACES** to persist the original compatible pickle structure.
5. Click **START DETECTION**. Use **STOP**, **RESUME**, and **RESTART** to
   control processing without opening another window.

The sidebar shows total, available, occupied, occupancy rate, source video,
frame size, source FPS, and the current status of each parking space. Video
processing runs in a background worker and the UI uses a bounded frame queue.

### Stop, resume, and restart

- **STOP** pauses at the current video position.
- **RESUME** continues from the paused position.
- **RESTART** returns to the first frame and starts detection again.
- Close the window to stop the worker and release the video resource.

### Space data compatibility

Parking spaces are saved as the original pickle structure:

```python
{
    "polylines": [numpy_array, ...],
    "area_names": ["1", "2", ...],
}
```

Existing `freedomtech` files can be loaded by the dashboard without
conversion.

### Tests

Run the geometry regression tests and compile check with:

````powershell
python -m pytest

### Build a standalone Windows application

Install development dependencies, then build the recommended directory distribution:

```powershell
python -m pip install -r requirements-dev.txt
python build.py --onedir
````

Use `python build.py --onefile` for a single executable. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for runtime data and verification details.

```

## Screenshots

### Automatic monitoring dashboard

![Automatic monitoring dashboard](img-demo.png)
```
