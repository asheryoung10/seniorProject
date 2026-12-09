# Raspberry Pi I/O and wiring

The rig runs on a Raspberry Pi 5 Model B. The table uses **BCM GPIO numbers** and separately gives the **physical pin** on the 40-pin header. MIPI CSI and USB are dedicated connectors. The mapping comes from the recorder configuration, the Desktop reference sources, and the Pi's boot configuration. [Raspberry Pi 40-pin GPIO reference](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#gpio)

| Peripheral or signal | Pi connection | Software interface and evidence |
| --- | --- | --- |
| Two InnoMaker OV9281 RAW V2 camera ribbons | CAM0 and CAM1 MIPI CSI connectors | Picamera2/libcamera. The deployed boot configuration has `dtoverlay=ov9281,cam0` and `dtoverlay=ov9281,cam1`. The tested Picamera2 ordering is index **0 left**, **1 right**. |
| Both camera trigger inputs | BCM23, physical pin **16**, shared fan-out | `/dev/gpiochip0`, line 23. Recorder holds the line low and sends one rising-edge pulse for both exposures. See [stereo capture](recorder/stereo.py) and the Desktop `Capture/stereoThread.py` and `trig_sig_pin_23.sh`. |
| Camera sensor control | CSI camera I²C buses **10** and **11** | `/dev/i2c-10` and `/dev/i2c-11`. The manufacturer trigger helper addresses each OV9281 at **0x60**. The bus numbers are control paths, and camera order is configured separately. |
| MPU-6050 SDA | BCM2, physical pin **3** | Header I²C bus 1, sensor address **0x68**. |
| MPU-6050 SCL | BCM3, physical pin **5** | `/dev/i2c-1`. The software polls the DMP FIFO over I²C. |
| ST7789V MOSI / SDA | BCM10, physical pin **19** | SPI0 data out. The panel's SDA label refers to display serial data in SPI mode. |
| ST7789V SCLK / SCL | BCM11, physical pin **23** | SPI0 clock via `/dev/spidev0.0`. |
| ST7789V CS | BCM5, physical pin **29** | GPIO-controlled active-low chip select used by the application. |
| ST7789V DC | BCM25, physical pin **22** | Command/data GPIO. |
| ST7789V RESET | BCM27, physical pin **13** | Display reset GPIO. |
| ST7789V BL | BCM18, physical pin **12** | Backlight control configured by the display driver. |
| Joystick microcontroller | Pi USB port | Serial at **9600 baud**, normally `/dev/ttyUSB0` or `/dev/ttyACM0`. Each line is `x,y,button` with axes 0–1023 and 1 meaning pressed. The GUI reverses X to match the mount. |
| Export drive | USB or other external connection | Refresh asks Raspberry Pi OS to mount a writable external filesystem, then the recorder copies complete sessions through its mount path. SD/MMC and NVMe drives are never export destinations. |

For the report's wiring diagram, confirm the actual power and ground pins, supply voltage at each module, and any camera-trigger level shifting on the harness. The software sources establish the signal assignments. They leave the module power wiring and the exact trigger pad voltage to physical inspection. The Pi GPIO signal level is 3.3 V. [Raspberry Pi GPIO voltage specifications](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#voltage-specifications)

## Camera trigger and clocking

The manufacturer binary in `~/Desktop/seniorProject/Capture/ov9281_libcamera/ov9281_trigger` enables or disables external trigger on the selected control bus. The sibling `source.c` is the reference register-write reconstruction. The Python recorder starts both sensor streams, programs the same shutter and gain, waits for matching sensor metadata, arms external trigger on both cameras, and checks for unsolicited frames. Then each GPIO pulse is paired with one CSI frame from each sensor. Sensor timestamps provide a frame-start skew check. A shared optical transition or electrical measurement can establish physical shutter overlap.

The camera spacing used for metric stereo is **101.6 mm**. The camera calibration captures native-resolution grayscale views, estimates the lens and relative camera geometry, and saves rectification and depth parameters. See [offline SLAM and data formats](README.offline-slam.md).

## Pi configuration and verification

The deployed `/boot/firmware/config.txt` enables header I²C and SPI and loads both OV9281 overlays. These are the lines relevant to the recorder I/O.

```ini
dtparam=i2c_arm=on
dtparam=spi=on
dtoverlay=ov9281,cam0
dtoverlay=ov9281,cam1
```

Check the detected cameras with `rpicam-hello --list-cameras`. Check the GPIO and bus assignments against the startup arguments in [config.py](recorder/config.py). The display initialization in [display.py](recorder/display.py) uses BCM5, 25, 27, and 18 and rotates the panel to the 320 × 240 landscape GUI. The Desktop `joystickTest/test.c` corroborates those four display GPIOs. The Desktop `displayTest/test.c` is an alternate CE0 test. [Raspberry Pi camera software and overlays](https://www.raspberrypi.com/documentation/accessories/camera-software.html#configuration)

To exercise the components separately, see [hardware tests](README.md#hardware-tests). The camera and IMU workers need access to the CSI pipeline, trigger GPIO, and I²C device nodes. The GUI uses the SPI display and USB serial device. The recorder service runs under the `team` account on the rig.
