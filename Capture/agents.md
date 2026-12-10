# Stereo and IMU recorder

Implement and validate the modular Python prototype in `python/` first. The eventual deliverable is a modular C++ recorder on the same Raspberry Pi. Keep hardware ownership, timestamp semantics, and file formats explicit so each part can be ported and compared against the Python measurements.

## Wiring inferred from the Desktop

| Device or signal | Pi connection | Evidence |
| --- | --- | --- |
| Both camera video links | CAM0 and CAM1 CSI ribbon connectors | The boot configuration loads an OV9281 overlay for each connector. |
| Both OV9281 V2 trigger inputs | Shared BCM23, physical pin 16, idle low with a rising-edge pulse | `Capture/stereoThread.py`, `stereoTrigger.py`, and `ov9281_libcamera/trig_sig_pin_23.sh` use gpiochip0 line 23. Confirm the fan-out, ground reference, and input electrical requirements on the assembled rig. |
| Camera control | `/dev/i2c-10` and `/dev/i2c-11`, each sensor at address `0x60` | `ov9281_trigger <bus> <0-or-1>` and `ov9281_libcamera/source.c`. The CSI control-bus numbers do not establish which lens is physically left. |
| MPU-6050 SDA and SCL | I²C bus 1, SDA BCM2/pin 3, SCL BCM3/pin 5, address `0x68` | `Capture/imuThread.py` uses bus 1 and polls the DMP FIFO. The software gives no evidence of an IMU interrupt wire. |
| ST7789V MOSI and SCLK | SPI0 MOSI BCM10/pin 19 and SCLK BCM11/pin 23, via `/dev/spidev0.0` | The working Python UI uses SPI0. The C tests corroborate the bus. |
| ST7789V CS, D/C, reset, backlight | CS BCM5/pin 29, D/C BCM25/pin 22, RESET BCM27/pin 13, BL BCM18/pin 12 | `Capture/gui.py` sets `pin_cs=5`. `joystickTest/test.c` records all four control lines. `displayTest/test.c` is an alternate test using hardware CE0. |
| Joystick | USB serial at 9600 baud, normally `/dev/ttyUSB0` or `/dev/ttyACM0` | The Arduino sends newline-delimited `x,y,button`, axes 0–1023, with 1 meaning pressed. The mounted X axis is reversed in the Python GUI. |
| Power and ground | Confirm on the harness | The scripts do not identify which header power or ground pins are wired, the camera trigger pad voltage, or any level shifting. |

GPIO numbers are BCM numbers throughout. [Raspberry Pi GPIO and SPI documentation](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html)

The on-device check confirmed Picamera2 index 0 is physically left and index 1 is physically right. The prototype uses that order for both previews and new recordings. Some reference scripts use the reverse mapping. Pass `--left 1 --right 0` to reverse it for a different rig.

## Reference projects

- `../seniorProject/Capture` contains the working Python recording, display, joystick and DMP examples. It also contains the AArch64 manufacturer trigger binary, its register-write reconstruction in `ov9281_libcamera/source.c`, and a PiSP timeout override. Use the manufacturer executable after starting both cameras and disable trigger mode during teardown. The on/off register sequences, I²C address and ioctl in the reconstruction match the manufacturer executable disassembly. The manufacturer can log a register-write error and still exit zero. The prototype checks its diagnostics and verifies that the cameras stop free-running.
- `../focus`, `../displayTest`, and `../joystickTest` provide raw-camera and native SPI/serial examples. The senior project also includes the enclosure CAD, assembly photos, and the screen-flash experiment.
- The Desktop `camdata` samples and `../seniorProject/Viewer/test.py` establish the `stereo_raw_v1` binary and `timestamp_ns,w,x,y,z` CSV contracts. Sample raw buffers are 400 × 1280 bytes per image. Preserve the native buffer in the recording and use the ISP grayscale plane for display.

## Work to verify on the rig

1. Run the stereo test. Check that neither camera returns frames between pulses, that each pulse yields one frame per side, and that the measured CSI frame-start skew stays within the selected threshold. Use a fast shared optical transition in both views or an electrical measurement to verify physical shutter overlap for SLAM. A shared trigger timestamp and CSI timing are software evidence.
2. Run the DMP test. Measure FIFO rate and overflow or backlog while the rig is stationary and moving. Verify the quaternion axes and host timestamp latency. The mount convention is +Y camera-right, +Z up, +X back toward the holder. In Extras, calibrate the rig upright on a level surface before starting Raw IMU preview. Verify the saved calibration is reused after restart. In Viewfinder, verify that Manual trigger holds the last image while the IMU and displayed rates continue to update. Check Reset pose in both previews.
3. Run the joystick/display test. Confirm panel rotation, four directions, center and button recovery.
4. On the integrated UI, exercise every preview mode and check that recording locks navigation to Stop recording. Compare stereo FPS with live viewfinder on and off, and verify that SPI stays idle during capture and finalization with live viewfinder off. Verify the exposure slider applies the same shutter to both previews. Record in Auto while moving between bright and dim scenes and verify that each shutter change appears in the manifest and that both cameras resume with matching settings. Check repeat start/stop, unplug and storage-full errors, and sustained capture throughput. Verify gallery thumbnails, synchronized playback, reported file size, and USB transfer progress. Confirm deletion using a disposable recording. Exercise the confirmed poweroff and restart actions under Extras after saving the run. Launch manually from the workspace root with `./python/run.sh`. Install boot startup and the two exact power commands with `./python/install-service.sh`. The installer replaces legacy startup from `capture-gui.service` with `stereo-recorder.service`.
5. Test Local SLAM on a well-lit, textured scene with a saved stereo fit. Confirm that it reports calibrated stereo and that translation and rotation change the projected view of the same world-anchored cube. Try a brief occlusion and return to a known view. In Depth mode, compare textured targets at measured ranges in both layouts. Stop each mode and start the normal recorder to verify device release. See [offline SLAM data formats](python/README.offline-slam.md) and [Raspberry Pi wiring](python/README.wiring.md).
6. In Extras, run Camera intrinsics with a fully visible checkerboard. Verify the inner corner dimensions, shared exposure and synchronized pair capture. Try Auto and verify that it skips held poses and accepts new sharp views. Gather tilted views at different distances, including sparse areas shown by the heatmap. Enter the measured side of one square in centimeters. Compare the fitted baseline to the rig's 10.16 cm spacing and check epipolar alignment in the rectified feed. Reopen the dated calibration folder through Extras and confirm the saved image pairs, timestamps, tile size, and rectification.
7. Port to C++ after the hardware tests establish the baseline. Reuse the same camera pairing checks, common clock, file formats, and hardware ownership. Validate a C++ dataset against the Python results.
