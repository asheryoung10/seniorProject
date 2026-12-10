# Recording and calibration files for offline SLAM

A stereo recording contains triggered left/right images and timestamped DMP orientations. A camera calibration supplies the projection, distortion, and stereo geometry for those images. Keep the calibration associated with the camera order, sensor mode, lenses, and mount used for capture.

## Recording folder

A finished capture lives under `python/recordings/<local-date-time>/` by default. USB export copies the recording folder.

| File | Contents |
| --- | --- |
| `session.json` | `stereo_imu_session_v1` manifest. For current recordings, `status: "complete"` marks a normally finalized session. `configuration.stereo` records camera order, trigger configuration, and requested settings. `streams.stereo` records pair count, measured rate, max frame-start skew, and any exposure changes. `streams.imu` records samples and FIFO statistics. |
| `stereo.bin` | Uncompressed native camera buffers and three timestamps per synchronized pair. |
| `quaternion.csv` | Header `timestamp_ns,w,x,y,z`. The four components are the MPU-6050 DMP orientation quaternion in scalar-first order. |

Older captures can lack the manifest or contain `acceleration.csv` instead. Check the available CSV header and use the schema from the version that wrote it.

### Binary layout

All binary integers are unsigned little-endian 64-bit values. The file starts with the JSON header length `H` (8 bytes), then `H` bytes of UTF-8 JSON. `frame_bytes` is the byte count of **one** camera buffer. Each fixed-size pair is laid out as follows.

| Offset within pair | Size | Contents |
| --- | --- | --- |
| 0 | 8 | GPIO trigger issue time |
| 8 | 8 | Left sensor frame-start time |
| 16 | 8 | Right sensor frame-start time |
| 24 | `frame_bytes` | Left image buffer |
| `24 + frame_bytes` | `frame_bytes` | Right image buffer |

Pair `i` (zero-based) starts at `8 + H + i * (24 + 2 * frame_bytes)`. Process complete pairs. A partial record at the end is an incomplete write. Current headers identify `stereo_raw_v1` and contain `sensor_size` as `[width, height]`, `stride_bytes`, `pixel_format`, `shape`, and `dtype`. The rig's common `R16` recording is `640 × 400` with a 1280-byte stride. The stored `uint8` array shape `[400, 1280]` describes raw bytes. Decode pixels as little-endian `uint16` with the specified row stride. The upper byte gives the rig's 8-bit monochrome view. For `R8` use the first `width` bytes of each row. The reader also recognizes the rig's older `[400, 1280]` headers without a pixel format.

### Timestamps and orientation

- Camera timestamps and quaternion timestamps in current recordings are Unix nanoseconds on the same per-session mapping. The recorder samples `CLOCK_BOOTTIME` and Unix time at startup and adds a fixed `epoch_ns - boot_ns` offset. Use the midpoint of the two sensor times for a stereo observation. The trigger time is available for synchronization diagnostics and as a fallback when sensor stamps are absent in an older capture.
- Keep timestamps as integers and subtract the first timestamp before converting to floating-point seconds. `right_sensor_ns - left_sensor_ns` gives signed frame-start skew. The recorder's default allowed absolute skew is 2 ms.
- DMP timestamps are host times taken just before reading a complete FIFO packet. They carry transport and FIFO latency. For a camera pose, use the bracketing IMU samples, normalize the quaternions, and account for sign equivalence before interpolating. The app's `ImuPlayback` uses normalized interpolation and a 150 ms age limit. Current recordings contain DMP orientation samples. A visual-inertial estimator that requires raw gyro and accelerometer samples needs a dataset containing those measurements.
- The camera frame uses right, down, forward axes. Local SLAM applies the known mounting-axis mapping and the left rectification rotation to its orientation prior. The checkerboard calibration estimates camera-to-camera geometry. A full visual-inertial camera-to-IMU transform and timing offset require their own calibration. See [Local SLAM's mount mapping](recorder/local_slam.py) and [wiring](README.wiring.md).

## Calibration folder

`python/calibrations/<local-date-time>/` is separate from the recordings directory. Choose **Extras → Camera intrinsics**, select the session, and choose **Export to USB** to copy it under `calibrations/<local-date-time>/` on the drive.

| File | Contents |
| --- | --- |
| `session.json` | `stereo_calibration_session_v1`. Camera indices in left/right order, native image size, checkerboard inner columns and rows, one square's measured side in cm, and the physical `baseline_m`. A draft may have a null tile size. |
| `pairs/000001/left.png`, `right.png` | Native grayscale calibration images. Repeat for each accepted pair. |
| `pairs/000001/pair.json` | Synchronized trigger and sensor timestamps in `CLOCK_BOOTTIME` nanoseconds, exposure, gain, and the matched left/right subpixel grids. The grids are indexed `[row][column][x_or_y]`. These timestamps belong to the calibration session's boot clock. |
| `intrinsics.json` | Fitted `stereo_intrinsics_v1` result. The app writes it after a successful fit. |

For native input, each side's `camera_matrix` is the pinhole matrix `K` and `distortion_coefficients` uses OpenCV's order `k1,k2,p1,p2,k3`. The `camera_index` values identify left and right. `rotation_left_to_right` and `translation_left_to_right_m` transform a 3-D point as `X_right = R @ X_left + T`. The stored translation is scaled to the physical 0.1016 m baseline. The `fitted_translation_left_to_right_m` and `fitted_baseline_m` fields retain the checkerboard estimate.

For rectified input, apply each side's `rectification_matrix` and `projection_matrix` together with the native `K` and distortion. Use the first three columns of the resulting projection as the camera matrix for that rectified image. If resizing, scale its focal lengths and principal point to the new pixel coordinates. The last column encodes stereo translation in the selected projection. The `disparity_to_depth_matrix` is OpenCV's `Q` for the **native-sized rectified images**. With left-minus-right disparity `d`, depth is `fx * baseline_m / (d - (cx_left - cx_right))` in meters for this horizontal rig. If using an OpenCV `StereoSGBM` signed fixed-point output, divide by 16 to get pixel disparity first. [OpenCV calibration, rectification, and disparity-to-depth reference](https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html)

## Minimal Python example

Run from the repository root with `PYTHONPATH=python` and NumPy, Pillow, and OpenCV installed. Replace the two folder names with the recording and calibration you want to use.

```python
from contextlib import closing
from itertools import chain
from pathlib import Path
import json

import cv2
from recorder.recordings import ImuPlayback
from recorder.stereo_geometry import CalibratedStereo
from recorder.stereo_recording import iter_stereo_pairs

recording = Path("python/recordings/<recording-date-time>")
calibration = Path("python/calibrations/<calibration-date-time>")
manifest = json.loads((recording / "session.json").read_text())
fit = json.loads((calibration / "intrinsics.json").read_text())
camera_order = tuple(manifest["configuration"]["stereo"]["camera_indices"])

with closing(iter_stereo_pairs(recording / "stereo.bin")) as pairs:
    first = next(pairs)
    native_size = first.left.shape[::-1]
    rectifier = CalibratedStereo(cv2, fit, native_size, camera_order, native_size)
    with closing(ImuPlayback(recording / "quaternion.csv")) as imu:
        for pair in chain((first,), pairs):
            left, right = rectifier.rectify((pair.left, pair.right))
            dt_seconds = (pair.timestamp_ns - first.timestamp_ns) / 1e9
            orientation = imu.at(pair.timestamp_ns)
            # Send the pair, timestamp, and optional attitude prior to your SLAM frontend.
```

For an offline pipeline that needs the original 16-bit buffers, pass `native=True` to `iter_stereo_pairs`. The example defaults to 8-bit images for feature detection.
