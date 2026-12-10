# Room scan: from a recording to a 3D room

One command turns a stereo recording into a 3D point cloud and mesh of the room. Processing
is offline: the Raspberry Pi only records, and everything below runs afterwards on a laptop.

```
record on the Pi  ->  copy the recording folder  ->  scan_recording.py  ->  view_room_v2.py
```

## 1. What you need

**Code.** Get these from the shared folder. The folder must be named `src/` (the scripts look for that name):

```
src/                                            original project code
experiments/room_v2/*.py                        room-scan pipeline and viewer
results/ninja_room_scan_v2/calibration_field/   calibration of our camera rig (1.1 MB)
pyproject.toml, uv.lock
```

The `.npy` files in `experiments/room_v2/` are leftover diagnostics and are not needed.
Together this is about 2 MB. Recordings and other results (`results/`, 1.9 GB) are not shared.
For GitHub, a `.gitignore` that keeps only the calibration out of `results/`:

```
__pycache__/
.venv/
experiments/room_v2/*.npy
results/*
!results/ninja_room_scan_v2/
results/ninja_room_scan_v2/*
!results/ninja_room_scan_v2/calibration_field/
```

**Python 3.11 or newer.** From the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install matplotlib numpy open3d opencv-python pyqtgraph pyside6
```

On Windows, activate with `.venv\Scripts\activate`.

**A recording folder.** It must look like this:

```
<recording folder>/
  stereo_export/
    left/  right/  timestamps.csv
  quaternion.csv        (optional: IMU log, used only to level the map)
```

## 2. Make the 3D room

```bash
python3 experiments/room_v2/scan_recording.py "/path/to/<recording folder>" --name my_room
```

- The result goes to `results/scans/my_room/`. Without `--name`, the folder name is used.
- A 410-frame recording took about 1.5 minutes on an Apple-silicon Mac. Longer recordings take longer.
- At the end it prints a summary and the command that opens the result.

What it does, in order:

| Step | What happens | Can stop or skip? |
|---|---|---|
| Alignment check | Checks that left/right image rows line up with our calibration | **Stops** if they do not (see section 5) |
| Camera path | Tracks the camera through the recording, then closes loops where a place is seen again | |
| Join | If tracking broke into two large pieces, tries to join them | Skipped if no reliable link |
| Levelling | Uses the IMU log for tilt and makes floor/ceiling heights consistent | Skipped if no `quaternion.csv` or too few floor/ceiling views |
| Depth + fusion | Stereo depth per frame, cross-checked with neighbouring frames, fused into a mesh | |
| Points | Keeps 3D points seen in at least 3 frames | |
| Planes | Flat walls/floor/ceiling as a separate layer | Skipped if none are large enough |
| Figures | `inside_views.png` and `dollhouse.png` | |

Every step and its result are written to `report.json`. The full log is `pipeline.log`.

## 3. Look at the result

```bash
python3 experiments/room_v2/view_room_v2.py --dir results/scans/my_room/final
```

| Option | Effect |
|---|---|
| `--measured-only` | Show only what was measured (no plane layers) |
| `--frame 200` | Start at the camera position of recording frame 200 |
| `--check` | Load everything and print sizes, without opening a window |

Mouse controls: left-drag rotates, right-drag (or Ctrl + left-drag) pans, the wheel zooms. Use the layer list on
the left to turn layers on and off.

**What the colours mean.** The cameras are monochrome, so colours are added on purpose:

| Colour | Meaning | Measured? |
|---|---|---|
| Grey | Points and surfaces from stereo depth, shaded with the image brightness | Yes |
| Blue tint | Plane layer: vertical surface (wall, curtain, large furniture side) | Yes, flattened |
| Tan tint | Plane layer: floor | Yes, flattened |
| Pale yellow tint | Plane layer: ceiling | Yes, flattened |
| **Red** | Small holes (< 40 cm) filled inside a plane | **No.** Never seen by the camera |

**Files in `final/`:**

| File | Content |
|---|---|
| `measured_points.ply` | Point cloud. Usually the easiest to read |
| `measured_mesh.ply` | Surface mesh; better for measuring and for planes |
| `measured_mesh_smooth.ply` | Same mesh, smoothed for display |
| `planes_supported.ply`, `planes_gap_filled.ply` | Plane layers (gap fill = red, not measured) |
| `poses.txt`, `frame_ids.txt` | Camera pose of each used frame |

Any PLY file also opens in MeshLab or CloudCompare.

## 4. How to record so it works

- Move slowly, keep views overlapping, and finish where you started (one closed loop).
- Stay 1-2 m from the walls. Depth beyond about 5 m is not used: its error grows quickly.
- Point the camera at the floor and ceiling now and then. The levelling step needs them.
- Plain, untextured walls give no stereo depth. A few printed sheets or tape marks help.
- Keep the lighting steady.
- **Do not touch the camera mount between calibration and recording.**

## 5. When it stops or looks wrong

| Message or symptom | Cause | What to do |
|---|---|---|
| `stopped: left/right rows do not line up with this calibration` | The cameras moved relative to each other, or it is a different rig | Recalibrate (`src/run_stereo_calibration.py`). `--skip-row-check` runs anyway, but depth will be wrong |
| `ModuleNotFoundError` for `dense_depth`, `export_session`, ... | The code folder is not named `src/` | Rename it to `src/` |
| `timestamps.csv not found` | Wrong folder given | Give the folder that **contains** `stereo_export/` |
| Only part of the room appears | Tracking broke and could not be joined | See `notes` in `report.json`; record again more slowly |
| No viewer window (SSH, remote machine) | Open3D needs a display | Copy `final/` to a computer with a screen, or look at the PNG figures |

## 6. Limits to know

- **Calibration.** It belongs to our rig as of 9 Nov 2026. Depth scale was checked against a
  tape-measured box: 1.713 m from the model against 1.7145 m by tape. Other distances, and the
  bedroom ceiling height (2.03 m in the model), have not been checked against a tape.
- Plain painted walls and dark sofas are often missing. The pipeline does not invent them.
- Red cells and anything not grey are not measurements.
- Each recording makes its own map. Two recordings are never merged automatically.

## Example

The 9 Nov "AROUND THE ROOM" recording:

```bash
python3 experiments/room_v2/scan_recording.py "$HOME/Downloads/ninjaBoxRecording/(AROUND THE ROOM) November_09_2026_at_04_56_48_PM" --name around_the_room
python3 experiments/room_v2/view_room_v2.py --dir results/scans/around_the_room/final
```
