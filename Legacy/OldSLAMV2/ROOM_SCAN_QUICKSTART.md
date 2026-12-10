# Room scan: quick start (Dec 2026)

Turns one stereo recording from the Pi rig into a 3D room you can walk through, plus a floor plan with objects.
Everything runs offline on a laptop.

## Setup

```bash
uv sync                      # or: pip install numpy opencv-python open3d matplotlib
```

## Scan a recording

The recording folder needs `stereo_export/` (with `timestamps.csv`) and, if available, `quaternion.csv` (IMU).

```bash
python3 experiments/room_v2/scan_recording.py ~/Downloads/<recording folder> --name my_room
```

Results go to `results/scans/my_room/`. This takes a few minutes. The steps are:

1. Row check against the calibration in `results/ninja_room_scan_v2/calibration_field/`. If left and right rows are
   off by more than 0.7 px, a row correction is fitted automatically. If they are far off (several px), it stops:
   recalibrate.
2. Visual odometry, loop closure, and joining of tracking pieces.
3. Levelling with the IMU (tilt only).
4. Surface fusion and the dense walk-through cloud (`dense_room.py`).
5. Floor, walls, ceiling and object clusters (`room_objects.py`), and wall surfaces (`wall_layers.py`).

## Look at it

```bash
python3 experiments/room_v2/walk_room.py --dir results/scans/my_room      # walk through (dense cloud)
```

In the window, open the side panel, set Mouse controls to **Fly**, then move with W/A/S/D and drag to look around.
`--frame N` starts at the camera of recording frame N.

```bash
python3 experiments/room_v2/view_objects.py --dir results/scans/my_room/objects   # objects with labels
open results/scans/my_room/objects/floor_plan.png
```

Check against the real video (photo next to the cloud seen from the same camera):

```bash
python3 experiments/room_v2/photo_vs_cloud.py --cloud results/scans/my_room/dense/room_points.ply \
    --surface-dir results/scans/my_room/final --data-root ~/Downloads/<recording folder>/stereo_export \
    --calibration-dir results/scans/my_room/calibration --frames 100 300 500 --output compare.png
```

## How the dense cloud is filtered

Each frame's stereo depth is turned into 3D points. A point is kept when the depth of the 3 frames before and after
it agrees. Those frames share almost the same pose error, so real surfaces pass and only bad stereo matches are
removed. The older rule required frames from anywhere in the recording to land in the same 1.2 cm cell, which pose
drift made impossible. On the same recording that rule kept 0.44 M points; this one keeps 6 M.

## Known limits

- When the camera passes the same place twice and the two poses disagree, surfaces appear twice.
- Plain walls with no texture give no stereo depth, so they stay empty.
- Turn slowly near plain walls and the ceiling. Fast turns break tracking, and frames that cannot be joined are
  left out.
- Object names come from size and height only (the cameras are monochrome; there is no trained detector).
