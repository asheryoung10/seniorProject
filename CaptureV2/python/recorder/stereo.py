from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
import subprocess
import time

from .config import PREVIEW_STREAM_SIZE, THUMBNAIL
from .exposure import metered_exposure, scene_luma
from .timing import boot_ns

FRAME_TIMEOUT = 1.0


@dataclass
class StereoPair:
    trigger: int
    sensor_times: tuple[int, int]
    frames: tuple
    previews: tuple
    luma: tuple = ()


def trigger_mode(binary, bus, enabled):
    result = subprocess.run([str(binary), str(bus), str(int(enabled))],
                            capture_output=True, text=True, timeout=3)
    output = f"{result.stdout}\n{result.stderr}".strip()
    # The vendor executable logs register failures but may still exit zero.
    failures = [line for line in output.splitlines() if "failed" in line.lower()]
    if result.returncode or failures:
        detail = "; ".join(failures) if failures else output or f"exit {result.returncode}"
        raise RuntimeError(f"Trigger helper failed on I2C bus {bus}: {detail}")


class Stereo:
    def __init__(self, config, *, native_luma=False):
        self.config = config
        self.native_luma = native_luma
        self.luma_size = PREVIEW_STREAM_SIZE
        self.resources = ExitStack()
        self.trigger_resources = ExitStack()
        self.applied = None
        self.armed = False
        self.requested_exposure = config.exposure_us
        self.cameras = []
        self.jobs = {}
        self.last_time = 0

    def __enter__(self):
        import lgpio

        config = self.config
        if not os.access(config.trigger_bin, os.X_OK):
            raise FileNotFoundError(f"OV9281 trigger executable missing: {config.trigger_bin}")
        os.environ.setdefault("LIBCAMERA_RPI_CONFIG_FILE",
                              os.path.join(os.path.dirname(__file__), "timeout.yaml"))
        from picamera2 import Picamera2

        self.gpio = lgpio
        with self.resources as resources:
            try:
                self.chip = lgpio.gpiochip_open(config.gpiochip)
            except lgpio.error as error:
                raise RuntimeError(f"Cannot open camera trigger device /dev/gpiochip{config.gpiochip}") from error
            resources.callback(lgpio.gpiochip_close, self.chip)
            lgpio.gpio_claim_output(self.chip, config.line, 0)
            resources.callback(lgpio.gpio_free, self.chip, config.line)
            resources.callback(lgpio.gpio_write, self.chip, config.line, 0)
            for index in config.camera_indices:
                camera = Picamera2(index)
                resources.callback(camera.close)
                mode = camera.sensor_modes[0]
                luma_size = tuple(mode["size"]) if self.native_luma else PREVIEW_STREAM_SIZE
                settings = camera.create_video_configuration(
                    main={"format": "YUV420", "size": luma_size},
                    raw={"format": mode["format"], "size": mode["size"]},
                    sensor={"output_size": mode["size"], "bit_depth": mode["bit_depth"]},
                    buffer_count=4, queue=False,
                    controls={"FrameDurationLimits": (3333, 3333), "AeEnable": False,
                              "ExposureTime": config.exposure_us, "AnalogueGain": config.gain},
                )
                camera.configure(settings)
                camera.start()
                self.cameras.append(camera)
            left, right = (camera.stream_configuration("raw") for camera in self.cameras)
            if any(left[field] != right[field] for field in ("format", "size", "stride")):
                raise RuntimeError("Left and right raw stream configurations differ")
            self.raw_config = left
            if self.native_luma:
                left_size, right_size = (tuple(camera.stream_configuration("main")["size"])
                                         for camera in self.cameras)
                if left_size != right_size or left_size != tuple(left["size"]):
                    raise RuntimeError("Both luma streams must match the native sensor mode")
                self.luma_size = left_size
            self.started_at = time.monotonic()
            resources.callback(self.trigger_resources.close)
            resources.callback(self._release_jobs)
            self.resources = resources.pop_all()
        return self

    def start(self, stop):
        if stop.wait(max(0, self.started_at + 1 - time.monotonic())):
            return False
        exposure = self.config.exposure_us
        if self.config.auto_exposure:
            for _ in range(5):
                level = self._prime(exposure, stop, meter=True)
                if level is None:
                    return False
                candidate = metered_exposure(exposure, *level)
                if abs(candidate - exposure) < 25:
                    break
                exposure = candidate
        return self.set_exposure(exposure, stop)

    def set_exposure(self, exposure, stop):
        # No GPIO pulse is issued during the control pipeline's settling frames.
        self.armed = False
        self._release_jobs()
        self.trigger_resources.close()
        self.applied = None
        if self._prime(exposure, stop) is None:
            return False
        for bus in self.config.camera_buses:
            # Register rollback before calling the helper, which may fail partway.
            self.trigger_resources.callback(trigger_mode, self.config.trigger_bin, bus, False)
            trigger_mode(self.config.trigger_bin, bus, True)
        if stop.wait(0.12):
            return False
        cutoff = boot_ns()
        for camera in self.cameras:
            self.jobs[camera] = camera.capture_request(wait=False, flush=cutoff)
        self.armed = self.check_quiet(stop)
        return self.armed

    @staticmethod
    def _sensor_controls(metadata):
        try:
            return int(metadata["ExposureTime"]), float(metadata["AnalogueGain"])
        except KeyError as error:
            raise RuntimeError(f"Camera metadata missing {error.args[0]}") from error

    @staticmethod
    def _controls_match(left, right):
        return left[0] == right[0] and math.isclose(left[1], right[1], rel_tol=0.0001)

    def _prime(self, exposure, stop, *, meter=False):
        changed = exposure != self.requested_exposure
        if changed:
            for camera in self.cameras:
                camera.set_controls({"ExposureTime": exposure, "AnalogueGain": self.config.gain})
            self.requested_exposure = exposure

        matching = 0
        prior = None
        deadline = time.monotonic() + 2
        for frame_index in range(60):
            with ExitStack() as release:
                results = []
                for side, camera in zip(("Left", "Right"), self.cameras):
                    self.jobs[camera] = camera.capture_request(wait=False)
                    request = self._wait(camera, deadline, stop, side)
                    if request is None:
                        return None
                    release.callback(request.release)
                    results.append(request)
                left, right = (self._sensor_controls(request.get_metadata()) for request in results)
                confirmed = frame_index >= (5 if changed else 0) and self._controls_match(left, right)
                if confirmed and abs(left[0] - exposure) <= 32 and abs(left[1] - self.config.gain) <= 0.13:
                    matching = matching + 1 if prior is not None and self._controls_match(left, prior) else 1
                    prior = left
                    if matching >= 2:
                        self.applied = left
                        if meter:
                            return tuple(scene_luma(self._luma(request)) for request in results)
                        return ()
                else:
                    matching = 0
        raise RuntimeError(f"Cameras did not settle at a common exposure near {exposure} us")

    def _luma(self, request):
        width, height = self.luma_size
        return request.make_array("main")[:height, :width]

    def check_quiet(self, stop, seconds=0.15):
        for camera in self.cameras:
            if camera not in self.jobs:
                self.jobs[camera] = camera.capture_request(wait=False)
        if stop.wait(seconds):
            return False
        for side, camera in zip(("Left", "Right"), self.cameras):
            try:
                request = camera.wait(self.jobs[camera], timeout=0)
            except TimeoutError:
                continue
            self.jobs.pop(camera)
            request.release()
            raise RuntimeError(f"{side} camera produced a frame without a GPIO pulse")
        return True

    def _release_jobs(self):
        with ExitStack() as release:
            for camera, job in self.jobs.items():
                camera.cancel_all_and_flush()
                try:
                    request = camera.wait(job, timeout=0)
                except (TimeoutError, CancelledError):
                    continue
                release.callback(request.release)
        self.jobs.clear()

    def _wait(self, camera, deadline, stop, side):
        while not stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{side} camera missed the GPIO trigger")
            try:
                request = camera.wait(self.jobs[camera], timeout=min(remaining, 0.05))
            except TimeoutError:
                continue
            self.jobs.pop(camera)
            return request
        return None

    def read(self, stop, *, raw=False, preview=False, luma=False, preview_size=THUMBNAIL):
        if not self.armed:
            raise RuntimeError("Stereo exposure was not verified before the trigger")
        for camera in self.cameras:
            if camera not in self.jobs:
                self.jobs[camera] = camera.capture_request(wait=False)
        trigger = boot_ns()
        self.gpio.gpio_write(self.chip, self.config.line, 1)
        self.gpio.gpio_write(self.chip, self.config.line, 0)
        deadline = time.monotonic() + FRAME_TIMEOUT
        frames, previews, grayscale, stamps, settings = [], [], [], [], []
        with ExitStack() as release:
            requests = []
            for side, camera in zip(("Left", "Right"), self.cameras):
                request = self._wait(camera, deadline, stop, side)
                if request is None:
                    return None
                release.callback(request.release)
                requests.append(request)
                metadata = request.get_metadata()
                stamp = metadata.get("SensorTimestamp")
                if stamp is None or not max(trigger, self.last_time + 1) <= stamp <= trigger + 100_000_000:
                    raise RuntimeError(f"{side} frame timestamp outside the trigger window")
                stamps.append(stamp)
                settings.append(self._sensor_controls(metadata))
            skew_ms = abs(stamps[0] - stamps[1]) / 1_000_000
            if skew_ms > self.config.max_skew_ms:
                raise RuntimeError(f"Stereo frame-start skew {skew_ms:.3f} ms exceeds "
                                   f"{self.config.max_skew_ms:g} ms")
            left, right = settings
            if not self._controls_match(left, right) or not self._controls_match(left, self.applied):
                raise RuntimeError(f"Triggered exposure mismatch: left {left}, right {right}, locked {self.applied}")
            for request in requests:
                if raw:
                    frames.append(request.make_array("raw"))
                if preview or luma:
                    plane = self._luma(request)
                    if luma:
                        grayscale.append(plane)
                    if preview:
                        if preview_size == self.luma_size:
                            previews.append(plane.tobytes())
                        else:
                            from PIL import Image
                            previews.append(Image.fromarray(plane).resize(preview_size).tobytes())
        self.last_time = max(stamps)
        return StereoPair(trigger, tuple(stamps), tuple(frames), tuple(previews), tuple(grayscale))

    def __exit__(self, exc_type, exc, traceback):
        self.resources.close()
