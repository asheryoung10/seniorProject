# SLAMV3: stereo SLAM workbench

A rewrite of SLAM.v2 as one Python package. The GUI calls the library directly, with no command-line scripts in
between. Recordings are loaded into memory straight from the recorder's folder, so no PNG export is needed. Every SLAM
result is saved inside the recording it came from.

SLAM.v2 is untouched and stays as the reference implementation.

## Run

```bash
uv sync                                   # or: pip install -r requirements.txt
python3 run_gui.py                        # uses .venv automatically if present (or: uv run run_gui.py)
python3 run_gui.py --recordings ../../recordings --calibrations ../../calibrations
.venv/bin/python -m slamv3.viewer ../../recordings/<recording>/slamOutput/<run>    # standalone 3D viewer (or any .ply)
.venv/bin/python tests/run_all.py         # tests, no pytest needed
```

## Workflow

Select a **calibration** from the `calibrations/` folder and a **recording** from the `recordings/` folder in the collapsible left sidebar (or toolbar):

| Tab | What it is for |
|---|---|
| **1 · Recording** | Step through the stereo pairs. Tick *Rectified* to see them undistorted and row-aligned with the selected calibration; the guide lines show whether rows match. The timeline shows dropped frames and IMU angles. |
| **2 · Features** | Run the corner detector on real frames and tune it. These are the same classes odometry uses, so what you see is what SLAM gets. Colours: green = has stereo depth (used), yellow = no right-image match, red = rejected as weak, magenta = rejected as flat. *Track +k* runs the real tracking and PnP step and reports inliers. **Use for SLAM** hands the settings to step 3. |
| **3 · Run SLAM** | Runs in a background thread. Every stage lists its status, result and time: rectification check → visual odometry → loop closure → dense cloud → save. Live views show the current frame with its inliers, a top-down trajectory per segment (replaced by the optimised path after loop closure, loops drawn in pink) and the dense depth map. |
| **4 · Results** | Runs saved for the selected recording. 3D cloud with the trajectory, Minecraft-style fly navigation (`Drag` look, `W/A/S/D` move, `Space`/`E` up, `Shift`/`C`/`Q` down, `Ctrl` sprint, `Wheel` speed, `F` toggle Orbit), a pose slider, follow-path, and *Camera view*. |

### Texture filters

Shi-Tomasi's `quality_level` is relative to the strongest corner in each image. In a frame showing only a plain wall,
noise amplified by CLAHE becomes the "strongest corner", so noise passes. Two absolute filters stop this, and both
default to off:

- `min_eigenvalue`: corner strength on the processed image.
- `min_local_contrast`: grey-level standard deviation around the corner in the raw image, before CLAHE.

Optional grid bucketing spreads the corners out. Tune all three per recording in tab 3: values that are too strict
also remove useful corners.

## Output

```
<recording>/slamOutput/<YYYY-mm-dd_HH-MM-SS>/
  run.json             all settings, per-stage results and timings
  calibration.json     the calibration used
  trajectory.csv       frame, time, map piece, state, rotation + position (rectified left camera -> world)
  trajectory_tum.txt   map piece 0 in TUM format (time tx ty tz qx qy qz qw)
  loops.csv            verified loop closures (frame pairs and inlier counts)
  point_cloud.ply      binary PLY, map piece 0
```

The **map pieces** are numbered by size. Piece 0 is the largest set of frames connected by odometry or loops, and only
it gets a point cloud. Segments that loop closure cannot join stay separate pieces, each in its own coordinate frame.

## Package layout

```
slamv3/
  config.py            every tunable parameter (dataclasses, saved in run.json)
  data/                recording discovery and loading into memory (stereo.bin new/old recorder, PNG export, IMU)
  calibration/         loading Capture `stereo_intrinsics_v1` + legacy JSON calibrations, Rectifier, row checks
  slam/                features, geometry, local map, odometry, loop closure, pose graph, dense cloud, output, pipeline
  viewer/              PLY I/O, OpenGL cloud view (Minecraft fly + orbit), standalone viewer
  gui/                 app state, workers (QThread), responsive widgets, one module per tab
calibrations/          legacy JSON calibrations (workspace ../../calibrations/ holds Capture calibrations)
tests/
```

The library (`data`, `calibration`, `slam`, `viewer/ply.py`) does not import Qt. Long calls take `progress(fraction, text)`
and `cancel()` callbacks. `SlamPipeline` reports through `on_event(kind, data)`, which is what the GUI listens to:

```python
from slamv3.data import load
from slamv3.calibration import StereoCalibration
from slamv3.slam import SlamPipeline
rec = load('~/Downloads/2026-12-07_15-56-05.833')
cal = StereoCalibration.load('calibrations/dec07_checkerboard.json')
result = SlamPipeline(rec, cal, on_event=lambda kind, data: None).run()
print(result.run.path, result.stats)
```

## Recording formats

- **New recorder:** the `stereo.bin` header has `timestamps`. Each image is the odd bytes of the 16-bit stream, and the
  stored camera B is the left camera, so streams are swapped on load.
- **Old recorder:** if `stereo_export/` exists its PNGs are used (pairs with a missing PNG are skipped). Otherwise
  `stereo.bin` is read unswapped.
- **IMU:** `quaternion.csv`, when present.

Only one recording is held in memory at a time. A 100 s recording (3000 pairs) takes about 1.5 GB.

## Not ported from SLAM.v2

IMU levelling, joining segments by hand, TSDF meshes and object extraction.
