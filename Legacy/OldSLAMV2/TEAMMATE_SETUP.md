# Running this code on another computer

This is the code only. Recordings, KITTI and earlier results are not included; `results/`
holds just the calibration files.

Python 3.11 or newer. From this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install matplotlib numpy open3d opencv-python pyqtgraph pyside6
python3 -m unittest discover -s tests
```

On Windows, activate with `.venv\Scripts\activate`.

## Make a map from a recording

A recording folder holds `left/`, `right/` and `timestamps.csv`
(no header: `timestamp_ns,left/1.png,right/1.png`).

```bash
python3 src/make_map.py --data-root "/path/to/stereo_export 3" \
    --calibration-dir results/stereo_export_3_refined --confirm-camera-setup
```

- `--calibration-dir` is required here, because the calibration files name the recording's
  path on the computer that made them, so the automatic search finds nothing elsewhere.
- `--confirm-camera-setup` states that the recording comes from the rig this calibration
  was made for. Do not pass it for a rig that has changed: recalibrate instead
  (`src/run_stereo_calibration.py`).
- Results go to `results/<folder>_map_own_ba/`. Add `--no-view` to skip the viewer window.

## Make a map from KITTI

```bash
python3 src/make_map.py --data-root "/path/to/kitti" --sequence 00
```

The folder needs `sequences/00/` with `image_0`, `image_1`, `calib.txt` and `times.txt`,
and `poses/00.txt` for scoring. No poses are saved here, so the full VO runs first
(about 24 minutes for sequence 00 on an Apple M5).

## View a finished map

`make_map.py` opens the viewer by itself. To open a map again:

```bash
python3 src/view_global_map.py --map-dir results/<folder>_map_own_ba/global_map
```

Left-drag rotates, right-drag pans, the wheel zooms.

## Good to know

- Some older scripts (`view_stereo_export.py`, `run_stereo_export_vo.py`,
  `live_vo_viewer.py` and others) default to a path on the original Mac. Always pass
  `--data-root` to them. README and docstrings show the same paths as examples.
- ORB-SLAM3 is an external comparison baseline, not part of this project's pipeline. Its
  binaries are not included, and `--tracker orbslam3` needs it built (`tools/orbslam3/build.sh`).
- To send the code on: `python3 tools/make_share_zip.py`.
