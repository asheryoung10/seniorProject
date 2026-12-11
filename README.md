# Visual SLAM Mapping System for Low-Cost 3D Environment Reconstruction

**Kyuwon Hwang · Yoonhyeok Oh · William Phillips · Asher Young**: Senior Project, Computer Engineering

A handheld stereo camera recorder and an offline SLAM workbench that, together, turn a walk through a room into a
camera trajectory and a dense 3D point cloud, without a LiDAR sensor.

<p align="center">
  <img src="Report/latex/figures/slam_results_point_cloud.png" alt="Dense point cloud of the lab with the optimised camera trajectory" width="900">
  <br>
  <em>A 42.1 m loop through the lab, reconstructed from the recorder's data: 26 million points plus the camera path.</em>
</p>

## Contents

- [Overview](#overview)
- [Results](#results)
- [The data-collection device](#the-data-collection-device)
- [The power-supply PCB](#the-power-supply-pcb)
- [Recorder software (`Capture/`)](#recorder-software-capture)
- [SLAM workbench (`SLAM/`)](#slam-workbench-slam)
- [Recording and calibration files](#recording-and-calibration-files)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Project history](#project-history)
- [Report and documentation](#report-and-documentation)

## Overview

Commercial 3D mapping platforms usually rely on LiDAR, which is expensive and power-hungry. This project uses two
low-cost global-shutter monochrome cameras and an IMU instead. Stereo gives metric depth (which a single camera cannot),
and the IMU's orientation helps when the images alone are not enough.

Running SLAM in real time on a small embedded computer is costly in compute, power and heat. So the system is split in two:

1. **Capture, on the device.** A battery-powered Raspberry Pi 5 records hardware-triggered stereo pairs and IMU
   orientation quaternions to local storage. It doesn't try to map anything, so capture stays reliable.
2. **Mapping, on a computer.** A Python workbench (`slamv3`) loads a recording and a calibration and runs
   rectification, visual odometry, loop closure, pose-graph optimisation and dense reconstruction. It never changes the
   raw recording, so the same data can be replayed as often as needed while calibration and algorithms are tuned.

```mermaid
flowchart LR
    subgraph Device["Handheld recorder (Raspberry Pi 5)"]
        CAM["2 × OV9281 cameras<br/>shared hardware trigger"] --> REC["Recorder app<br/>SPI display + joystick"]
        IMU["MPU-6050<br/>DMP quaternions"] --> REC
        UPS["Custom UPS PCB<br/>3S 18650 pack"] -. power .-> REC
        REC --> FILES[("stereo.bin<br/>quaternion.csv<br/>session.json")]
    end
    FILES -- "USB drive" --> WB
    subgraph Host["Laptop / desktop"]
        WB["SLAMV3 workbench"] --> OUT[("point_cloud.ply · mesh.ply<br/>trajectory.csv · loops.csv")]
    end
```

## Results

Measured on a closed-loop indoor lab recording (`2026-12-07_16-25-22.130`) with a checkerboard calibration from the
same rig. These numbers are from the final report.

| Metric | Measured value |
|---|---|
| Recording duration | 140.6 s |
| Synchronised stereo pairs | 4,204 (29.9 fps, 1 gap) |
| IMU quaternion samples | 5,633 (~40 Hz, 0 overflows) |
| Max left/right frame-start skew | 40 µs |
| Raw stereo stream | 4.30 GB (`stereo.bin`) |
| Calibration baseline / focal length | 9.9 cm / f<sub>x</sub> = 555.1 px |
| Rectified row error | 0.18 px median |
| Initial visual odometry | 4,189 frames posed (2 segments, median 337 PnP inliers) |
| Loop closure / relocalisation | 133 loops kept, 8 relocalised |
| Final trajectory | 4,197 of 4,204 frames (99.8 %), 42.1 m |
| Dense point cloud | 26,038,088 points |

A capture gap split visual odometry into two segments (orange and green, left). Loop closure merged them into one
continuous trajectory (right).

<table>
  <tr>
    <td align="center"><img src="Report/latex/figures/slam_loop_before.png" alt="Trajectory before loop closure: two disconnected segments" width="430"><br><em>Before: two odometry segments</em></td>
    <td align="center"><img src="Report/latex/figures/slam_loop_after.png" alt="Trajectory after loop closure: one merged map" width="430"><br><em>After: 133 verified loops merge them</em></td>
  </tr>
</table>

There was no motion-capture ground truth, so accuracy is judged by internal consistency: the epipolar alignment,
the overlap of the loop closures, and the depth agreement between views.

## The data-collection device

<table>
  <tr>
    <td align="center" width="50%"><img src="Report/latex/figures/components.jpeg" alt="Major subassemblies of the recorder" width="420"><br><em>Raspberry Pi 5 and cameras, front shell, frame, display and joystick</em></td>
    <td align="center" width="50%"><img src="Report/latex/figures/cadBreakdown.png" alt="Exploded CAD view of the enclosure" width="360"><br><em>Exploded CAD view of the enclosure</em></td>
  </tr>
</table>

| Part | Details |
|---|---|
| Computer | Raspberry Pi 5 (8 GB) with an NVMe SSD on a PCIe 3.0 adapter, so the raw stereo stream is never dropped |
| Cameras | 2 × Innomaker OV9281 V2, global shutter, monochrome, 640 × 400, on CSI `CAM0` (left) and `CAM1` (right), 101.6 mm baseline |
| Synchronisation | One trigger line (GPIO BCM23) fires both cameras; sensors configured over I²C buses 10 and 11 by the `ov9281_trigger` helper. Each pair stores the trigger time and both sensors' frame-start times |
| IMU | MPU-6050 on I²C bus 1 (address `0x68`); its DMP outputs orientation quaternions at ~40 Hz |
| Controls | 320 × 240 ST7789V SPI display and a joystick read by an Arduino (the Pi has no ADC), sent over USB serial |
| Power | Custom UPS board with a 3S1P 18650 pack ([below](#the-power-supply-pcb)) |
| Enclosure | 3D-printed clamshell designed in FreeCAD, built to keep the camera baseline and IMU rigid after calibration |

The recorder's software runs the display, stereo capture, IMU capture and USB export as separate processes, so
Python's global interpreter lock never slows capture down. The on-device workflow goes from the viewfinder to
recording, checkerboard calibration, the recordings browser and USB export:

<p align="center">
  <img src="Report/latex/figures/capture_ui_workflow.jpeg" alt="On-device display workflow, steps 1 to 5" width="850">
</p>

<table>
  <tr>
    <td align="center"><img src="Pictures/completeDevicePluggedIn.jpg" alt="Complete device" width="260"><br><em>Complete device</em></td>
    <td align="center"><img src="Pictures/deviceNoTopShell.jpg" alt="Device with the top shell removed" width="260"><br><em>Top shell removed</em></td>
    <td align="center"><img src="Pictures/BothSidesOfShell.jpg" alt="Both halves of the shell" width="260"><br><em>Both halves of the shell</em></td>
  </tr>
</table>

## The power-supply PCB

A two-layer uninterruptible power supply board, designed in KiCad, fabricated and populated by the team. It keeps
the Pi, the cameras and the SSD running when the wall adapter is unplugged, so a recording can continue untethered.
The USB-C input and the 3S1P 18650 pack (12.6 V full) both feed a shared `SYSTEM` rail.

| Stage | Part | Role |
|---|---|---|
| USB-PD sink | TPS25730D | Requests a 15 V contract from the USB-C adapter with resistor straps (no firmware). Includes ESD protection and status LEDs |
| Charger | BQ24133 | Power-path selection, ~1 A charging, and throttling of charge current when the Pi needs more |
| Battery monitor | BQ7791501 | Cell voltages, current, temperature, passive balancing and charge/discharge MOSFET protection |
| Buck regulator | TPS56837 | ~5.1 V output at up to 5 A |
| eFuse | TPS259814L | Soft start, and trips on sustained overload above 5.73 A |
| Ideal diode | LM74700-Q1 | Blocks reverse current |
| Outputs | J5 (JST VH, 5 A), J4 (USB-A, 3 A) | Test points `VBUS1`, `VOUT1` and `GND1` for bench measurements |

<table>
  <tr>
    <td align="center" colspan="2"><img src="Report/latex/figures/ups_schematic.png" alt="Top-level UPS schematic" width="760"><br><em>Top-level schematic</em></td>
  </tr>
  <tr>
    <td align="center"><img src="Report/latex/figures/ups_front_copper.png" alt="Front copper layer" width="400"><br><em>Front copper</em></td>
    <td align="center"><img src="Report/latex/figures/ups_back_copper.png" alt="Back copper layer" width="400"><br><em>Back copper</em></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><img src="Report/latex/figures/ups_board.png" alt="Populated UPS prototype" width="300"><br><em>Populated prototype</em></td>
  </tr>
</table>

The final design, with its JLCPCB Gerbers, BOM and pick-and-place files, is in [`Rasp_UPS_5A/`](Rasp_UPS_5A). The
earlier revision is in [`RaspUPS/`](RaspUPS).

## Recorder software (`Capture/`)

[`Capture/python/`](Capture/python) is the Python recorder that runs on the Pi. It installs as a systemd service, so
it starts at boot on the SPI display.

- **Viewfinder** with automatic or manual shared exposure, zoom, the live IMU orientation, and stereo, IMU and display
  update rates.
- **Recording** of triggered stereo pairs and DMP quaternions, with an optional live preview. The preview is turned off
  or slowed down so it never costs capture rate.
- **Stereo calibration wizard.** It finds the checkerboard in both cameras and saves `intrinsics.json` plus every board
  pair it used.
- **Recordings gallery** with playback synchronised to the IMU, delete, and **export to a USB drive** with verified copying.
- **Extras:** a local SLAM preview, depth mode, raw IMU preview and IMU calibration, a joystick test, and power off or restart.

The details are in its own READMEs: [usage](Capture/python/README.md), [wiring and pinout](Capture/python/README.wiring.md)
and [file formats for offline SLAM](Capture/python/README.offline-slam.md). [`Capture/ov9281_trigger`](Capture) is the
camera vendor's ARM64 trigger helper, and [`Capture/agents.md`](Capture/agents.md) has the design notes and wiring evidence.

## SLAM workbench (`SLAM/`)

[`SLAM/slamv3/`](SLAM/slamv3) is a Python package (NumPy, OpenCV, Open3D) with a PySide6 desktop app. The GUI calls the
library directly. Every SLAM run is saved inside the recording it came from, under `slamOutput/`.

<table>
  <tr>
    <td align="center"><img src="Report/latex/figures/slam_gui_recording_step.png" alt="Recording playback with the IMU timeline" width="430"><br><em>Recording playback and IMU timeline</em></td>
    <td align="center"><img src="Report/latex/figures/slam_gui_calibration_step.png" alt="Calibration check" width="430"><br><em>Calibration selection and epipolar check</em></td>
  </tr>
</table>

**The pipeline**

1. **Load and rectify.** It reads `stereo.bin` (memory-mapped when large), `quaternion.csv` and `session.json`. The
   calibration is turned into remap tables that remove lens distortion and line up matching rows. A check matches SIFT
   features across sample pairs and refuses calibrations whose median row error is above 1.2 px.
2. **Features and visual odometry.** It detects corners in the left image and finds each one in the right image with
   KLT optical flow, checked both ways. Matches are triangulated into 3D points, and the points are tracked into the next
   frame to solve its pose (PnP inside RANSAC, then Levenberg–Marquardt refinement). When tracking fails it tries older
   keyframes, then the local map, and if both fail it starts a new segment.
3. **IMU aid (optional).** It fits the camera-to-IMU rotation from the data itself. The IMU rotation then predicts
   where features will move, rejects PnP poses that disagree with it, adds rotation edges to the pose graph, and levels
   the map with gravity. When frames are skipped, as in fast motion, it doubled the largest connected map on a long recording.
4. **Loop closure and pose graph.** Keyframes are matched by thumbnail and ORB features. A loop is kept only if PnP
   agrees in both directions, within 10 cm and 3°. The Open3D pose graph merges segments, prunes bad edges and
   optimises again.
5. **Dense reconstruction.** Half-resolution SGBM disparity with a per-pixel **confidence**. Pixels above the
   confidence threshold are checked against neighbouring frames and averaged into 1 cm voxels. They are also fused into
   a TSDF volume, from which marching cubes builds a **mesh** whose threshold can be adjusted.
6. **Outputs:** `point_cloud.ply` (each point carries its source frame and confidence), `mesh.ply`, `trajectory.csv`,
   `trajectory_tum.txt`, `loops.csv`, `calibration.json` and `run.json`.

<table>
  <tr>
    <td align="center"><img src="Report/latex/figures/slam_features_unfiltered.png" alt="Loose corner threshold: many noisy corners" width="430"><br><em>Loose threshold: 1,500 corners, mostly wall noise</em></td>
    <td align="center"><img src="Report/latex/figures/slam_features_filtered.png" alt="Tuned corner threshold: structural corners with stereo depth" width="430"><br><em>Tuned: 368 corners, 258 with stereo depth</em></td>
  </tr>
</table>

**The app's five tabs**

| Tab | What it is for |
|---|---|
| **1 · Recording** | Step through raw or rectified stereo pairs, with a timeline showing dropped frames and IMU angles |
| **2 · Features** | Choose the detector (Shi-Tomasi, Harris, FAST, ORB, SIFT; AGAST, AKAZE and BRISK on OpenCV 4.x) and tune it on real frames. **Compare** runs every detector on the same frames so you can pick from the numbers. Settings save as presets |
| **3 · Depth** | Dense stereo on one frame, with its depth and confidence maps. The **confidence threshold** decides which depth pixels reach the cloud and the mesh |
| **4 · Run SLAM** | Runs the pipeline in the background, with per-stage results and timings, live tracked features and a top-down trajectory |
| **5 · Results** | 3D viewer for the cloud and mesh, with orbit or first-person fly controls (`W/A/S/D`). Point brightness, contrast and confidence filters; a live mesh threshold; the source stereo pair of the current frame and a timeline to scrub through, showing **which points came from which frame** |

<p align="center">
  <img src="Report/latex/figures/slam_gui_run_step.png" alt="Run SLAM tab during a run" width="800">
  <br><em>Run SLAM: stage timings, tracked features and the trajectory before loop closure</em>
</p>

These screenshots are from the final report. The app has since been restyled and gained the confidence, mesh, IMU,
detector-choice and point-source features above, plus thumbnails in the recording and calibration pickers.
[`SLAM/README.md`](SLAM/README.md) documents every tab and setting.

## Recording and calibration files

A recording folder written by the recorder (and read, never changed, by the workbench):

| File | Contents |
|---|---|
| `session.json` | Manifest: camera order, trigger settings, pair count, measured rate, frame-start skew, IMU statistics, and the clock offset shared by both streams |
| `stereo.bin` | Raw 16-bit frames (640 × 400, 1280-byte stride) plus three 64-bit timestamps per pair: trigger, left frame start and right frame start |
| `quaternion.csv` | `timestamp_ns,w,x,y,z`, the MPU-6050 DMP orientation, scalar first |
| `slamOutput/<run>/` | Added by the workbench: one folder per SLAM run |

A calibration folder holds `intrinsics.json` (K, distortion, R, T and rectification), `session.json`, and the board
pairs it was computed from under `pairs/`. Older calibrations saved as single JSON files are in
[`SLAM/calibrations/`](SLAM/calibrations). Recordings themselves are not stored in this repository (`*.bin` is ignored)
because a single one is several GB.

## Repository layout

| Folder | What is in it |
|---|---|
| [`Capture/`](Capture) | The recorder that runs on the Pi: [`python/recorder/`](Capture/python/recorder) (app, stereo and IMU workers, calibration, export), [`python/tests/`](Capture/python/tests), systemd service and install script, and the camera trigger helper |
| [`SLAM/`](SLAM) | The offline workbench: [`slamv3/`](SLAM/slamv3) (`data`, `calibration`, `slam`, `gui`, `viewer`), [`tests/`](SLAM/tests), legacy JSON calibrations, and `run_gui.py` |
| [`CAD/`](CAD) | FreeCAD housings. [`Version1/`](CAD/Version1) is the first recorder housings (`.FCStd`, `.3mf`); [`Version2/`](CAD/Version2) is the final clamshell assembly with camera, Pi, display, joystick and MPU-6050 mounts (`.FCStd`, `.stl`, `.step`) |
| [`Rasp_UPS_5A/`](Rasp_UPS_5A) | Final UPS PCB: KiCad schematics and layout, 3D model, footprints, and the JLCPCB fabrication outputs ([`KiCad/jlcpcb/`](Rasp_UPS_5A/KiCad/jlcpcb)) |
| [`RaspUPS/`](RaspUPS) | Earlier revision of the UPS PCB |
| [`Report/`](Report) | Final report in LaTeX ([`latex/`](Report/latex): `main.tex`, `sections/`, `figures/`, compiled [`main.pdf`](Report/latex/main.pdf)) and [`feedbackAndDocumentation/`](Report/feedbackAndDocumentation) (proposal, rubric, feedback) |
| [`Pictures/`](Pictures) | Photos and demos of the prototypes used in this README |
| [`Legacy/`](Legacy) | Earlier code, kept for reference: [`CaptureOld/`](Legacy/CaptureOld) (first threaded capture scripts and libcamera trigger tools), [`OldSLAMV1/`](Legacy/OldSLAMV1) (first dataset viewer), and [`OldSLAMV2/`](Legacy/OldSLAMV2) (SLAM v2 scripts, experiments, results and room-scan guides) |

## Getting started

**On the Raspberry Pi (recorder):**

```bash
cd Capture
./python/run.sh                 # open the recorder on the SPI display
./python/install-service.sh     # optional: start it automatically at boot
```

Package setup, overlays and permissions are in [`Capture/python/README.md`](Capture/python/README.md).

**On a laptop or desktop (SLAM workbench, Python 3.11+):**

```bash
cd SLAM
uv sync                         # or: pip install -r requirements.txt
python3 run_gui.py              # pick the recordings and calibrations folders once; they are remembered
python3 tests/run_all.py        # tests
```

Copy a recording to the computer (the recorder's **Export** puts it on a USB drive), choose it and a calibration in
the sidebar, then work through the tabs from left to right.

## Project history

<table>
  <tr>
    <td align="center" width="33%"><img src="Pictures/oldModelHandHeld.png" alt="First handheld prototype" width="240"><br><em>First model: glued together, cameras mounted vertically and rotated in software</em></td>
    <td align="center" width="33%"><img src="Pictures/usage.gif" alt="Early prototype in use" width="280"><br><em>The early shell with the original viewer; under 30 Hz capture</em></td>
    <td align="center" width="33%"><img src="Pictures/stereoImageViewerGUI.png" alt="Early stereo image viewer" width="260"><br><em>Early stereo image viewer</em></td>
  </tr>
  <tr>
    <td align="center"><img src="Pictures/ShellVersions.jpg" alt="Housing iterations" width="240"><br><em>Housing iterations before the final clamshell</em></td>
    <td align="center"><img src="Pictures/CADscreenshot.png" alt="CAD of the final housing" width="280"><br><em>CAD of the final housing</em></td>
    <td align="center"><img src="Pictures/shell3dPrinting.jpg" alt="3D printing the housing" width="240"><br><em>Printing the final housing</em></td>
  </tr>
  <tr>
    <td align="center"><img src="Pictures/raspberrypi.jpg" alt="Raspberry Pi 5" width="240"><br><em>Raspberry Pi 5</em></td>
    <td align="center"><img src="Pictures/Cameras.webp" alt="OV9281 camera modules" width="200"><br><em>OV9281 camera modules</em></td>
    <td align="center"><img src="Pictures/rotationDemo.gif" alt="IMU rotation demo" width="280"><br><em>Early IMU orientation demo (<a href="Pictures/rotationDemo.mp4">video</a>)</em></td>
  </tr>
</table>

The capture software went from threaded Python scripts ([`Legacy/CaptureOld`](Legacy/CaptureOld)) to the multi-process
recorder in [`Capture/`](Capture), which reaches a sustained 30 Hz with the IMU recording at the same time. The SLAM
code went from a dataset viewer ([`Legacy/OldSLAMV1`](Legacy/OldSLAMV1)) to a set of scripts with dense walk-through
clouds ([`Legacy/OldSLAMV2`](Legacy/OldSLAMV2)) to the current workbench in [`SLAM/`](SLAM).

## Report and documentation

- Final report: [`Report/latex/main.pdf`](Report/latex/main.pdf) (source in [`Report/latex/`](Report/latex))
- Project proposal, writing rubric and feedback: [`Report/feedbackAndDocumentation/`](Report/feedbackAndDocumentation)
- Recorder: [usage](Capture/python/README.md) · [wiring](Capture/python/README.wiring.md) · [file formats](Capture/python/README.offline-slam.md)
- SLAM workbench: [`SLAM/README.md`](SLAM/README.md)
- SLAM v2 guides: [room scan quick start](Legacy/OldSLAMV2/ROOM_SCAN_QUICKSTART.md) · [room scan guide](Legacy/OldSLAMV2/ROOM_SCAN_GUIDE.md) · [teammate setup](Legacy/OldSLAMV2/TEAMMATE_SETUP.md)
