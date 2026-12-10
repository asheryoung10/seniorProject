# Raspberry Pi stereo recorder

See the [offline SLAM data format guide](README.offline-slam.md) for parsing captures and the [Raspberry Pi wiring guide](README.wiring.md) for the report.

Run this from the project root to open the GUI on the SPI panel.

```sh
./python/run.sh
```

The launcher uses `python/.venv` if present, otherwise the system interpreter. Set `RECORDER_PYTHON` to use a different interpreter. You can also run it by absolute path from any directory. Command-line options pass through to the app.

To recreate the environment on Raspberry Pi OS, enter the `python/` directory, install the system camera bindings and the GPIO, SPI, I²C and serial packages, then use the system interpreter for the virtual environment.

```sh
sudo apt install python3-venv python3-picamera2 python3-lgpio python3-rpi-lgpio python3-spidev python3-smbus python3-serial python3-pil python3-numpy
/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
PY=.venv/bin/python
```

The app defaults to `ov9281_libcamera/ov9281_trigger` inside this project. Pass `--trigger-bin /path/to/ov9281_trigger` when the executable is stored elsewhere. The user running the app needs access to the two CSI cameras, the GPIO chip, SPI0, I²C buses 1, 10 and 11, and the USB serial port. Run `rpicam-hello --list-cameras` on the Pi to verify both sensors appear. The Desktop rig uses the `ov9281,cam0` and `ov9281,cam1` overlays plus SPI and I²C on the header. The wiring and evidence are in [agents.md](../agents.md).

## Start automatically on this Pi

Exit any manually started recorder, then run the installer once from this project's root. It renders the systemd unit with this installation's path, so the project may be moved before installation.

```sh
./python/install-service.sh
```

It prompts for administrator authorization, disables and stops the legacy `capture-gui.service`, and enables and starts `stereo-recorder.service` as `team`. It also grants the exact `/usr/bin/systemctl poweroff` and `/usr/bin/systemctl reboot` commands to `team` through sudo. Subsequent use of the confirmed power buttons does not prompt for a password.

```sh
systemctl is-enabled capture-gui.service stereo-recorder.service
systemctl status stereo-recorder.service
journalctl -u stereo-recorder.service -b
```

For a manual hardware test after installation, stop the service with `sudo systemctl stop stereo-recorder.service` so the GUI and the test can take turns using the hardware. Start it again with `sudo systemctl start stereo-recorder.service`.

## On the display

Use the joystick directions to move between the home tiles and press to select. The header shows the free space on the filesystem used for recordings.

- **Layout** switches between side-by-side feeds with controls below and stacked feeds with controls on the right. Manual exposure, Viewfinder, live recording, playback, Local SLAM, Depth mode, and Camera intrinsics share the selection. Use left/right for horizontal action rows and up/down for vertical action columns. Stereo feeds preserve their aspect ratio. The controls and circular IMU axis indicator stay outside the images.
- In **Viewfinder**, toggle either camera, the quaternion IMU preview, or manual trigger. Select **Auto** or the saved **Manual** shutter and then **Start**. **Reset pose** makes the current orientation the neutral pose. In manual trigger mode each press of **Trigger** captures one synchronized pair, shows its timing skew, and holds the previews until the next press. The preview shows the selected camera sides while both sensors remain paired. Camera 0 is left and camera 1 is right. This ordering also applies to recordings. To swap the mapping on another rig, launch with `--left 1 --right 0`.
- Open **Manual exposure** from the main menu to adjust the shared shutter. Highlight the slider, press to grab it, move along the track, and press again to release it. The vertical layout uses a slider on the right. The horizontal layout uses a bottom slider. **Zoom -**, **1x**, and **Zoom +** adjust or reset the center zoom from 1x to 10x. Select **Save** to keep the shutter and return to the main menu.
- Viewfinder and recording each have their own **Auto** or **Manual** selection. Auto meters both cameras at startup and periodically during continuous viewing and recording. When the shutter changes, the worker pauses triggers until both cameras confirm the new shared setting. Analogue gain stays fixed.
- Under **Record**, choose the exposure mode and select **Start recording**. **Live viewfinder** is on by default and shows both feeds and the IMU axis indicator. Choose **Stop recording** to save. Turn live preview off to keep the SPI display idle during capture. In that mode the red dot and starting shutter and gain stay on screen, and pressing the joystick stops and saves. Every new session records DMP quaternions, and both modes report average stereo pairs per second after saving. Default output is `python/recordings/`. Use `--output /path/to/folder` to change it.
- Live Viewfinder and live recording show **LCD FPS** from completed SPI updates, **Stereo Hz** from accepted pairs, and **IMU Hz** from samples read. The rates update about once a second. A dash means the stream is inactive or the first measurement is pending. In manual trigger mode the stereo rate drops to zero between isolated shots.
- **Recordings** shows a 3-by-3 gallery with the first left-camera frame and capture date for each session. Move in any direction between covers and press to open playback. Move past a visible top or bottom row to scroll when the corresponding arrow is shown. Move left from the first column to return home. In playback, the IMU orientation is synchronized to the stereo timestamps. Adjust **Step** with up/down in horizontal layout or left/right in vertical layout. Step 1 plays every pair and step 10 advances ten pairs per displayed image. Select **Frames** to pause at the current pair and step one pair at a time. Up goes forward and down goes back in horizontal layout. Right goes forward and left goes back in vertical layout. Select **Play** to resume. The other actions are **Export**, **Delete**, **Layout**, and **Back**. Deletion requires a separate confirmation.
- To copy a session, connect a writable external drive, open the session in **Recordings**, and choose **Export**. Refresh asks Raspberry Pi OS to mount any unmounted USB or other hot-pluggable external filesystem, then lists writable mounts. This uses `udisksctl` (provided by the `udisks2` package). After updating the recorder, run `./python/install-service.sh` once to install the policy that permits its background service to mount removable or detachable media. It never offers the recorder's SD card or NVMe drive. The progress bar reports bytes copied, with a pulsing indicator that stays active while the app copies or syncs files. The exported folder uses the recording's local date and time, for example `2026-12-06_12-14-30.012`. Wait for **Export complete**, then eject through the OS. FAT32 has a 4 GiB per-file limit.
- **Extras** contains **Camera intrinsics**, **Local SLAM**, **Depth mode**, **Raw IMU preview**, **Calibrate IMU**, **Joystick test**, and the power actions. To use raw preview, set the rig upright on a level table with +Z up, open **Calibrate IMU**, and start calibration. The saved calibration is reused after restart. **Reset pose** zeros position, velocity, and orientation in the raw preview. Translation drifts over time. For **Joystick test**, hold the button for one second to return. For **Power off Pi** or **Restart Pi**, choose the same action on the confirmation screen.

## Stereo camera calibration

Install the OpenCV Python bindings on the Pi with `sudo apt install python3-opencv`. The recorder's system-site-packages environment can then import them. The calibration wizard loads OpenCV when opened.

1. Open **Extras → Camera intrinsics → New calibration**. Keep the entire checkerboard and its white margin visible in both cameras. **Light** grabs the common shutter setting. Move left/right for side-by-side feeds or up/down for stacked feeds, then press to release. **Layout** switches the feeds between those arrangements.
2. Select **Capture** when both views agree. Check the frozen corner overlays and count the intersections inside the pattern. For example, ten squares across and seven down gives nine inner columns and six inner rows. Use **Confirm** to keep this pair and lock that board size, or **Retry** to return to the live search.
3. Move the board around the field of view at different tilts and distances. **Add** saves a distinct pose when the confirmed checkerboard is visible in both feeds. **Auto** saves pairs when both detections are sharp and the pose differs enough from the saved captures. Orange cells indicate areas with fewer observations. Use **Heat** to toggle the overlay. Aim for about 20 varied poses, including near each edge. **Done** requires eight accepted pairs.
4. Enter the measured side length of one square in `00.00 cm` format. Left/right selects a digit and up/down changes it. Press to solve or select **More poses** to return to the live collector. If the fit fails, add tilted views or reopen the session later. The image pairs and entered tile size are already saved.
5. Inspect the **Rectified stereo** live view, reprojection RMS, and fitted baseline. The fit is saved automatically and **More** lets you collect additional views. From **Extras → Camera intrinsics**, select a fitted session and choose **Open rectified viewfinder**. Choose **Resume calibration** for an unfinished session. The menu also recognizes earlier `intrinsics_*.json` files in the recordings folder.

To copy a calibration, select it in **Extras → Camera intrinsics**, choose **Export to drive**, and select a mounted external drive. The dated folder goes under `calibrations/` on the drive. It contains the saved image pairs, timestamps, session metadata, and the fitted intrinsics when available. The progress bar and pulsing sync indicator work like recording export. Wait for **Export complete** before ejecting the drive.

Each session has a dated folder under `python/calibrations/`. Use `--calibration-output /path/to/folder` to change that location. The folder contains `session.json` with the board dimensions, tile size, and 10.16 cm baseline, plus native grayscale `left.png` and `right.png` images and timestamped detected corners for every accepted pair. The solver chooses up to 24 varied poses and filters reprojection outliers. A successful fit writes `intrinsics.json` with both camera matrices, distortion coefficients, the fitted and baseline-scaled stereo geometry, and the rectification maps' input matrices. The rectified viewfinder rebuilds depth geometry from the saved fit when it opens an older 10 cm calibration. [OpenCV camera calibration and rectification](https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html)

## Local SLAM

1. From the main menu, choose **Extras → Local SLAM → Start**. Hold the Pi still and aim it at a well-lit scene with textured surfaces at different distances.
2. When **Begin SLAM** appears, press it to place a cube roughly 0.8 m in front of the starting camera pose. Walk slowly around it while keeping the cube and surrounding scene in view.
3. The display shows both synchronized feeds, with the projected cube in the left scene and tracking status beside or below the images. If tracking is lost, return toward a previously seen view. Select **Stop** to release the cameras and IMU, then choose **Back** to return to the recorder.

Local SLAM automatically uses the newest saved fit compatible with the active camera order and native sensor mode. It rectifies both synchronized views, triangulates metric landmarks with the calibrated projections, and rotates the timestamped DMP orientation prior into the rectified left camera frame. It localizes against a bounded set of keyframes. Frames, landmarks, and poses stay in RAM. The first tracked view is the cube's world origin. When a compatible fit is unavailable, the display identifies approximate stereo geometry. That fallback estimates alignment from stereo correspondences using a 101.6 mm baseline and nominal 72° horizontal field of view. The `--slam-baseline-mm` and `--slam-hfov` options apply to the fallback.

## Depth mode

Open **Extras → Depth mode → Start** after saving a compatible calibration. The mode uses the newest matching fit and shows the rectified left image alongside a live depth map. Warm colors indicate nearer surfaces and cool colors indicate farther ones over **0.35–5 m**. Dark areas indicate unavailable estimates, such as occlusions, low texture, and values outside that range. The readout gives the median valid depth near the image center, overall valid coverage, and depth update rate. Use **Layout** to switch between horizontal and vertical views and **Stop** to release the cameras. The mode runs in memory. [OpenCV StereoSGBM](https://docs.opencv.org/4.10.0/d2/d85/classcv_1_1StereoSGBM.html)

## Hardware tests

Close the GUI before running these commands so each test can open its devices. Run them from `python/` and set `PY` to `.venv/bin/python` or another Python interpreter with the required packages.

```sh
"$PY" -m tests.stereo --pairs 120 --output /tmp/stereo-test.bin
"$PY" -m tests.imu --samples 200 --output /tmp/quaternion-test.csv
"$PY" -m tests.joystick_display
```

The stereo test checks that neither camera delivers frames during quiet periods before and between pulses. It rejects missing, stale, or excessively skewed frames and reports CSI frame-start skew and GPIO-to-frame delay. The default cutoff is 2 ms and can be changed with `--max-skew-ms`. Both cameras use the same exposure and gain settings, initially 2500 µs and 4×. The manual slider covers 1–3000 µs, the shutter range used with the existing high-speed sensor configuration. Use `--exposure-us` to set the initial value, `--gain` for shared analogue gain, and `--fps` for pulse rate. The worker waits for both sensors to report matching controls before arming the trigger. It verifies exposure, gain and frame timing on every captured pair. [Picamera2 control and metadata reference](https://pip-assets.raspberrypi.com/categories/652-raspberry-pi-camera-module-2/documents/RP-008156-DS-7-picamera2-manual.pdf?disposition=inline#page=80) Confirm shutter overlap separately with a shared optical transition visible to both cameras or with an electrical measurement. [Picamera2 sensor timestamp reference](https://github.com/raspberrypi/picamera2/issues/821)

The IMU test prints timestamped DMP quaternions and measures the observed packet rate, FIFO backlog and overflows. Divider 4 targets about 40 packets/s with this DMP firmware. Move the unit to test orientation and hold it still to check drift. The joystick test displays live axes, button state and counts. After it starts, move the stick in every direction and press and release the button. Use Ctrl+C to exit.

## Files and timing

New recordings contain `stereo.bin`, `session.json`, and `quaternion.csv` with columns `timestamp_ns,w,x,y,z`. The IMU timestamp is taken before reading the DMP packet. Older recordings containing `acceleration.csv` continue to play and export.

The stereo binary retains the reference viewer's length-prefixed JSON header and left/right raw buffers. Its timestamps report GPIO pulse issue and each camera's independent CSI frame start. The GPIO timestamp is taken immediately before the rising-edge write. Both streams use the same fixed conversion from Linux boot time to Unix nanoseconds. The manifest stores the conversion, actual starting shutter and gain, final capture counts, and mean stereo pairs per second in `streams.stereo.fps`. The mean uses the first and last saved triggers and includes gaps between captures. Each entry in `streams.stereo.exposure_changes` identifies the first saved pair using the new settings, numbered from 1. Interrupted or failed captures can remain in hidden `.partial` directories for inspection and are excluded from export.

The UI, stereo capture and IMU capture run in independent OS processes to avoid a shared Python GIL during capture. The serial input has its own I/O thread. The stereo and IMU processes each write their own stream directly and send only reduced previews through shared memory. USB export runs in its own process.

## Software tests

```sh
"$PY" -m unittest discover -s tests -p 'test_*.py' -v
```
