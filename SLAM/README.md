# SLAMV3: stereo SLAM workbench

A rewrite of SLAM.v2 as one Python package. The GUI calls the library directly, with no command-line scripts in
between. Recordings are loaded into memory straight from the recorder's folder, so no PNG export is needed. Every SLAM
result is saved inside the recording it came from.

SLAM.v2 is untouched and stays as the reference implementation.

## Run

```bash
pip install -r requirements.txt
python3 run_gui.py                        # or: python3 -m slamv3.gui
python3 run_gui.py --recordings ~/Downloads
python3 -m slamv3.viewer ~/Downloads/<recording>/slamOutput/<run>    # standalone 3D viewer (or any .ply)
python3 tests/run_all.py                  # tests, no pytest needed
```

## Workflow (one tab per step)

| Tab | What it is for |
|---|---|
| **1 · Recording** | Step through the stereo pairs. Tick *Rectified* to see them undistorted and row-aligned with the selected calibration; the guide lines show whether rows match. The timeline shows dropped frames and IMU angles. |
| **2 · Calibration** | Pick a saved calibration, or make one from a checkerboard recording. **Find the board** searches every n-th frame. Each frame is labelled *both clean / left only / found, not clean / no board*, and the left/right views show the corners OpenCV found. You can also show the normalised, inverted image it actually searched. Untick bad frames; the coverage figures and heat map show whether the views are varied enough. **Calibrate** picks *full* (lenses + stereo pose) or *keep lenses* (stereo pose + depth scale) automatically and explains why. It checks the result (board squares measured in 3D, rectified row error) and shows the pair rectified with the new calibration before you save it to `calibrations/`. |
| **3 · Features** | Run the corner detector on real frames and tune it. These are the same classes odometry uses, so what you see is what SLAM gets. Colours: green = has stereo depth (used), yellow = no right-image match, red = rejected as weak, magenta = rejected as flat. *Track to frame +k* runs the real tracking and PnP step and reports inliers. The contrast and corner-strength maps, plus clicking a pixel, tell you where to set the filters. *Test on sample frames* tabulates the result across the recording. **Use for SLAM** hands the settings to step 4. |
| **4 · Run SLAM** | Runs in a background thread. Every stage lists its status, result and time: rectification check → visual odometry → loop closure → dense cloud → save. Live views show the current frame with its inliers, a top-down trajectory per segment (replaced by the optimised path after loop closure, loops drawn in pink) and the dense depth map. |
| **5 · Results** | Runs saved for the selected recording. 3D cloud with the trajectory, a pose slider, fly-along, and *Look through the camera*, which renders from the selected pose with the camera's own lens next to the rectified photo of that frame. |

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
  calibration/         model + Rectifier, checkerboard detection, quality checks, full / keep-lens solvers
  slam/                features, geometry, local map, odometry, loop closure, pose graph, dense cloud, output, pipeline
  viewer/              PLY I/O, OpenGL cloud view, standalone viewer
  gui/                 app state, workers (QThread), widgets, one module per tab
calibrations/          saved calibrations (JSON, compatible with SLAM.v2 stereo_calibration.json)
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
