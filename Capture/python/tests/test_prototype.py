import argparse
from dataclasses import dataclass
import io
from itertools import count
import json
from math import cos, radians, sin
import os
from pathlib import Path
import pty
import struct
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image, ImageColor

from recorder.app import RecorderApp, system_power
from recorder.camera_layout import CameraLayout
from recorder.config import PREVIEW_STREAM_SIZE, THUMBNAIL, THUMB_BYTES, ImuConfig, StereoConfig, stereo_args, stereo_config
from recorder.exposure import ExposureControl, ExposureSettings, metered_exposure
from recorder.display import ACCENT, BACKGROUND, DISABLED_PANEL, DRAG_COLOR, HEIGHT, PANEL, RECORD_RED, WIDTH, Screen
from recorder.export import FILES, UsbMount, completed_recordings, export_recording
from recorder.files import STEREO_TIMES, StereoWriter
from recorder.imu import Imu, RawImu
from recorder.imu_calibration import ImuCalibration, fit_upright
from recorder.imu_model import AXES, draw_orientation, projected_axes
from recorder.imu_pose import IDENTITY, STANDARD_GRAVITY, ZERO, InertialPose, conjugate, multiply, rotate
from recorder.joystick import Joystick, Navigation, Reading, parse_packet
from recorder.recording_names import date_name
from recorder.session import CONTEXT, Session
from recorder.stereo import Stereo, StereoPair, trigger_mode
from recorder.timing import boot_ns, epoch_anchor
from recorder.workers import StereoCommands, imu_calibration_loop, imu_loop, raw_imu_loop, stereo_loop


@dataclass
class FakeConfig:
    fail: bool = False
    exposure_us: int = 2500
    auto_exposure: bool = False
    single_shot: bool = False


def fake_worker(name, config, folder, anchor, stop, gate, status, preview_enabled, display, commands, capture_gate):
    with status:
        status.send(("ready", None))
        if not gate.wait(5):
            raise TimeoutError("Test worker did not receive start")
        if getattr(config, "fail", False):
            status.send(("error", "simulated hardware failure"))
            return
        if name == "stereo":
            shutter = 1800 if config.auto_exposure else config.exposure_us
            status.send(("exposure", (shutter, shutter - 4, 4.0)))
        if capture_gate is not None:
            status.send(("armed", None))
            while not capture_gate.wait(0.02):
                if stop.is_set():
                    status.send(("done", {}))
                    return
        name_on_disk = {"stereo": "stereo.bin", "imu": "quaternion.csv"}
        if folder:
            (folder / name_on_disk[name]).write_text(name, encoding="utf-8")
        if preview_enabled.is_set():
            with display.get_lock():
                if name == "stereo":
                    display.get_obj()[:] = bytes([80]) * (THUMB_BYTES * 2)
                else:
                    display.get_obj()[:] = IDENTITY
        status.send(("started", None))
        if preview_enabled.is_set():
            status.send(("rate", 22.1 if name == "stereo" else 40.0))
        if not stop.wait(5):
            raise TimeoutError("Test worker did not receive stop")
        result = {"test_items": 1, "fps": 23.4} if name == "stereo" else {"test_items": 1}
        status.send(("done", result))


class FakeRequest:
    def __init__(self, stamp, exposure=2500, gain=4.0):
        self.stamp = stamp
        self.exposure = exposure
        self.gain = gain
        self.released = False

    def get_metadata(self):
        return {"SensorTimestamp": self.stamp, "ExposureTime": self.exposure, "AnalogueGain": self.gain}

    def release(self):
        self.released = True


class FakeCamera:
    def __init__(self, request=None):
        self.request = request

    def capture_request(self, wait=False, flush=None):
        return object()

    def wait(self, job, timeout):
        if self.request is None:
            raise TimeoutError
        request, self.request = self.request, None
        return request


class FakeGpio:
    def __init__(self):
        self.writes = []

    def gpio_write(self, chip, line, value):
        self.writes.append((chip, line, value))


class PrototypeTests(unittest.TestCase):
    def wait_for(self, session, predicate):
        deadline = time.monotonic() + 7
        while time.monotonic() < deadline:
            session.poll()
            if predicate():
                return
            time.sleep(0.01)
        self.fail("Timed out waiting for session state")

    def test_spawned_recording_is_published_and_exported(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            session = Session({"stereo": FakeConfig(), "imu": FakeConfig()},
                              base / "recordings", worker_target=fake_worker)
            try:
                self.wait_for(session, lambda: session.started)
                self.assertEqual(completed_recordings(base / "recordings"), [])
                session.stop()
                self.wait_for(session, lambda: session.finished)
                self.assertIsNone(session.error)
                self.assertEqual(completed_recordings(base / "recordings"), [session.saved])
                manifest = json.loads((session.saved / "session.json").read_text())
                self.assertEqual(manifest["streams"]["imu"]["test_items"], 1)
                self.assertRegex(session.saved.name, r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d\.\d{3}$")
                mount_path = base / "usb"
                mount_path.mkdir()
                mount = UsbMount(mount_path, "/dev/test", mount_path.stat().st_dev, "ext4")
                with patch("recorder.export.usb_mounts", return_value=[mount]):
                    exported = Path(export_recording(session.saved, mount))
                    with self.assertRaises(FileExistsError):
                        export_recording(session.saved, mount)
                for name in FILES:
                    self.assertEqual((exported / name).read_bytes(), (session.saved / name).read_bytes())
                self.assertEqual(list(mount_path.iterdir()), [exported])
            finally:
                session.close()

    def test_recording_menu_locks_and_spi_stays_idle_until_capture_stops(self):
        with TemporaryDirectory() as directory:
            app = RecorderApp({"stereo": FakeConfig(), "imu": FakeConfig()}, Path(directory))
            app.settings = ExposureSettings(False, 2500)
            with patch("recorder.app.Session", side_effect=lambda *args, **kwargs: Session(
                    *args, **kwargs, worker_target=fake_worker)):
                try:
                    app.input("right")
                    app.input("press")
                    self.assertEqual(app.page, "record_setup")
                    app.input("down")
                    app.input("down")
                    app.input("press")
                    self.assertFalse(app.recording_live)
                    app.input("up")
                    app.input("up")
                    app.input("press")
                    session = app.session
                    buffer = Image.new("RGB", (WIDTH, HEIGHT))
                    screen = Screen(buffer)
                    with patch.object(screen, "home", wraps=screen.home) as menu:
                        panel = SimpleNamespace(buffer=buffer, update=Mock())
                        app.render(screen, panel, "/dev/ttyUSB0", None)
                        self.assertEqual(menu.call_args.args[2], "Starting recording...")
                        self.assertEqual(buffer.getpixel((143, 61)), ImageColor.getrgb(DISABLED_PANEL))
                        self.assertEqual(buffer.getpixel((200, 45)), ImageColor.getrgb(ACCENT))
                        self.assertFalse(session.capture_gate.is_set())
                        self.assertEqual(app.choices()[app.selected], "Stop recording")

                        self.wait_for(session, lambda: session.ready_for_display)
                        self.assertFalse(session.started)
                        self.assertFalse((session.folder / "stereo.bin").exists())
                        panel.update.side_effect = lambda: self.assertFalse(session.capture_gate.is_set())
                        app.render(screen, panel, "/dev/ttyUSB0", None)
                        panel.update.side_effect = None
                        self.assertTrue(session.configurations["stereo"].auto_exposure)
                        self.assertEqual(menu.call_args.args[2], "Recording  |  Auto start  1,796 us  4x")
                        self.assertEqual(buffer.getpixel((17, 202)), ImageColor.getrgb(RECORD_RED))
                        self.assertTrue(session.capture_gate.is_set())
                        self.wait_for(session, lambda: session.started)

                        for action in ("up", "down", "left", "right"):
                            app.input(action)
                        app.select_menu("Viewfinder")
                        app.select_menu("Power off Pi")
                        self.assertEqual(app.page, "menu")
                        self.assertEqual(app.choices()[app.selected], "Stop recording")
                        self.assertFalse(any(event.is_set() for event in session.preview.values()))
                        app.render(screen, panel, None, None)
                        app.input("press")
                        self.assertTrue(session.stop_event.is_set())
                        app.render(screen, panel, "/dev/ttyUSB0", None)
                        self.assertEqual(panel.update.call_count, 2)
                        self.assertEqual(menu.call_count, 2)

                        self.wait_for(session, lambda: session.finished)
                        app.poll()
                        app.render(screen, panel, "/dev/ttyUSB0", None)
                        self.assertEqual(panel.update.call_count, 3)
                        self.assertEqual(menu.call_args.args[2], "Recording saved  |  23.4 FPS")
                        self.assertFalse(menu.call_args.kwargs["locked"])
                        manifest = json.loads((session.saved / "session.json").read_text())
                        self.assertEqual(manifest["streams"]["stereo"]["fps"], 23.4)
                finally:
                    app.close()

    def test_capture_workers_wait_for_the_recording_display(self):
        for name, loop, constructor in (("stereo", stereo_loop, "Stereo"), ("imu", imu_loop, "Imu")):
            with self.subTest(stream=name), TemporaryDirectory() as directory:
                stop, gate, capture_gate, armed, read = (Event() for _ in range(5))
                gate.set()

                def read_sample(*args, **kwargs):
                    read.set()
                    stop.set()
                    return None

                def status(message):
                    if message[0] == "armed":
                        armed.set()

                with patch(f"recorder.workers.{constructor}") as device_factory:
                    device = device_factory.return_value.__enter__.return_value
                    device.applied = (2500, 4.0)
                    device.read.side_effect = read_sample
                    worker = Thread(target=loop, args=(FakeConfig(), Path(directory), epoch_anchor(),
                                    stop, gate, SimpleNamespace(send=status), Event(), None, None, capture_gate))
                    worker.start()
                    try:
                        self.assertTrue(armed.wait(2))
                        device.read.assert_not_called()
                        if name == "imu":
                            device.start.assert_not_called()
                        capture_gate.set()
                        self.assertTrue(read.wait(2))
                    finally:
                        stop.set()
                        worker.join(2)
                    self.assertFalse(worker.is_alive())

    def test_live_recording_uses_its_own_options_and_shows_stereo_pose_and_rate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"stereo": FakeConfig(), "imu": ImuConfig(1, 0x68, 4)}
            app = RecorderApp(config, root)
            with patch("recorder.app.Session", side_effect=lambda *args, **kwargs: Session(
                    *args, **kwargs, worker_target=fake_worker)):
                try:
                    app.select_menu("Record")
                    self.assertEqual(app.page, "record_setup")
                    self.assertTrue(app.recording_live)
                    setup = Mock()
                    app.draw(setup, "USB")
                    self.assertTrue(setup.record_setup.call_args.kwargs["live_preview"])
                    app.input("down")
                    app.input("press")
                    self.assertTrue(app.settings.manual)
                    app.selected = 0
                    app.input("press")
                    session = app.session
                    self.assertTrue(session.configurations["stereo"].auto_exposure)
                    self.assertEqual(set(session.configurations), {"stereo", "imu"})
                    self.wait_for(session, lambda: session.ready_for_display)
                    screen = Mock()
                    panel = SimpleNamespace(buffer=Mock(), update=Mock())
                    app.render(screen, panel, "USB", None)
                    self.assertTrue(session.capture_released)
                    self.wait_for(session, lambda: session.started and len(session.rates) == 2)
                    app.render(screen, panel, "USB", None)
                    args, kwargs = screen.preview.call_args
                    self.assertEqual(args[:3], ("Recording", bytes([80]) * (THUMB_BYTES * 2), IDENTITY))
                    self.assertEqual(kwargs["rates"][1:], (22.1, 40.0))
                    self.assertTrue(kwargs["recording"])
                    self.assertEqual(kwargs["actions"], ("Stop recording", "Layout"))
                    app.input("right")
                    app.input("press")
                    self.assertFalse(session.stop_event.is_set())
                    app.draw(screen, "USB")
                    self.assertEqual(screen.preview.call_args.kwargs["layout"], CameraLayout.VERTICAL)
                    app.input("up")
                    app.input("press")
                    self.wait_for(session, lambda: session.finished)
                    app.poll()
                    self.assertEqual(app.status(), "Recording saved  |  23.4 FPS")
                    self.assertTrue((session.saved / "quaternion.csv").is_file())
                finally:
                    app.close()

    def test_imu_indicator_draws_labeled_axes_on_a_round_panel(self):
        image = Image.new("RGB", (90, 90), BACKGROUND)
        draw_orientation(image, IDENTITY, (45, 45), 66, background=PANEL)
        self.assertEqual(image.getpixel((13, 13)), ImageColor.getrgb(BACKGROUND))
        colors = set(image.getdata())
        self.assertIn(ImageColor.getrgb(PANEL), colors)
        pixels = np.asarray(image, dtype=np.int16)
        for _, _, color, _ in AXES:
            delta = np.abs(pixels - ImageColor.getrgb(color)).sum(axis=2)
            self.assertLess(delta.min(), 20)
        x, y, z = projected_axes(IDENTITY)
        self.assertLess(x[2], 0)
        self.assertGreater(y[0], 0)
        self.assertGreater(z[1], 0)
        shifted = Image.new("RGB", image.size, BACKGROUND)
        draw_orientation(shifted, IDENTITY, (45, 45), 66, background=PANEL, position=(0, 1, 0))
        self.assertNotEqual(image.tobytes(), shifted.tobytes())

    def test_imu_indicator_yaw_follows_the_device(self):
        for yaw, expected_direction in ((45, -1), (-45, 1)):
            with self.subTest(yaw=yaw):
                half_angle = radians(yaw / 2)
                x, _, _ = projected_axes((cos(half_angle), 0, 0, sin(half_angle)))
                # The cameras face along -X.
                self.assertGreater(expected_direction * -x[0], 0)

    def test_home_routes_to_extras_and_raw_preview_requires_calibration(self):
        with TemporaryDirectory() as directory, patch("recorder.app.Session") as session_factory:
            app = RecorderApp({"stereo": FakeConfig(), "imu": ImuConfig(1, 0x68, 4)}, Path(directory))
            app.input("down")
            self.assertEqual(app.choices()[app.selected], "Recordings")
            app.input("down")
            app.input("press")
            self.assertEqual(app.page, "extras")
            self.assertNotIn("Trigger test", app.choices())
            app.input("down")
            app.input("press")
            self.assertIn("Calibrate IMU", app.status())
            session_factory.assert_not_called()
            app.imu_calibration = ImuCalibration(ZERO, ZERO)
            app.input("press")
            self.assertEqual(app.page, "raw_imu_live")
            self.assertEqual(set(session_factory.call_args.args[0]), {"raw_imu"})

    def test_menu_power_actions_require_confirmation(self):
        for label, command in (("Power off Pi", "poweroff"), ("Restart Pi", "reboot")):
            with self.subTest(label=label), TemporaryDirectory() as directory:
                app = RecorderApp({"stereo": FakeConfig(), "imu": FakeConfig()}, Path(directory))
                with patch("recorder.app.system_power") as power:
                    app.select_menu("Extras")
                    app.selected = app.choices().index(label)
                    app.input("press")
                    app.input("press")
                    self.assertEqual(app.page, "extras")
                    app.finish_power_action()
                    power.assert_not_called()

                    app.input("press")
                    app.input("down")
                    app.input("press")
                    app.finish_power_action()
                    power.assert_called_once_with(command)
                    self.assertTrue(app.exit)

    def test_camera_defaults_match_the_rigs_left_and_right(self):
        parser = argparse.ArgumentParser()
        stereo_args(parser)
        self.assertEqual(stereo_config(parser.parse_args([])).camera_indices, (0, 1))
        swapped = parser.parse_args(["--left", "1", "--right", "0"])
        self.assertEqual(stereo_config(swapped).camera_indices, (1, 0))

    def test_reboot_is_sent_to_systemctl(self):
        with patch("recorder.app.subprocess.run") as run:
            run.return_value.returncode = 0
            system_power("reboot")
        self.assertEqual(run.call_args.args[0],
                         ["/usr/bin/systemctl", "--no-ask-password", "reboot"])

    def test_power_fallback_matches_the_exact_sudoers_commands(self):
        for action in ("poweroff", "reboot"):
            with self.subTest(action=action), patch("recorder.app.os.geteuid", return_value=1000), patch(
                    "recorder.app.subprocess.run") as run:
                run.side_effect = [Mock(returncode=1), Mock(returncode=0)]
                system_power(action)
                self.assertEqual(run.call_args_list[0].args[0],
                                 ["/usr/bin/systemctl", "--no-ask-password", action])
                self.assertEqual(run.call_args_list[1].args[0],
                                 ["/usr/bin/sudo", "-n", "/usr/bin/systemctl", action])

    def test_failed_worker_stops_other_stream_and_hides_partial(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            session = Session({"stereo": FakeConfig(True), "imu": FakeConfig()},
                              root, worker_target=fake_worker)
            try:
                self.wait_for(session, lambda: session.finished)
                self.assertEqual(session.error, "simulated hardware failure")
                self.assertIsNone(session.saved)
                self.assertEqual(completed_recordings(root), [])
            finally:
                session.close()

    def fake_stereo(self, left=None, right=None):
        stereo = Stereo(StereoConfig(Path("trigger"), (1, 0), (10, 11), 0, 23,
                                     30, 2, 2500, 4))
        stereo.chip = 17
        stereo.armed = True
        stereo.applied = (2500, 4.0)
        stereo.gpio = FakeGpio()
        stereo.cameras = [FakeCamera(left), FakeCamera(right)]
        return stereo

    def test_stereo_has_one_pulse_and_two_distinct_sensor_timestamps(self):
        trigger = boot_ns()
        left = FakeRequest(trigger + 700)
        right = FakeRequest(trigger + 1300)
        stereo = self.fake_stereo(left, right)
        with patch("recorder.stereo.boot_ns", return_value=trigger):
            pair = stereo.read(Event())
        self.assertEqual(stereo.gpio.writes, [(17, 23, 1), (17, 23, 0)])
        self.assertEqual(pair.sensor_times, (left.stamp, right.stamp))
        self.assertTrue(left.released and right.released)

    def test_full_size_stereo_preview_keeps_isp_luma_pixels(self):
        trigger = boot_ns()
        left, right = FakeRequest(trigger + 700), FakeRequest(trigger + 1300)
        width, height = PREVIEW_STREAM_SIZE
        left_plane = np.arange(height * width, dtype=np.uint8).reshape(height, width)
        right_plane = 255 - left_plane
        chroma = np.zeros((height // 2, width), dtype=np.uint8)
        for request, plane in ((left, left_plane), (right, right_plane)):
            request.make_array = Mock(return_value=np.vstack((plane, chroma)))
        stereo = self.fake_stereo(left, right)
        with patch("recorder.stereo.boot_ns", return_value=trigger):
            pair = stereo.read(Event(), preview=True, preview_size=PREVIEW_STREAM_SIZE)
        self.assertEqual(pair.previews, (left_plane.tobytes(), right_plane.tobytes()))

    def test_stereo_rejects_stale_skewed_and_untriggered_frames(self):
        trigger = boot_ns()
        cases = [(trigger - 1, trigger + 700, "outside the trigger window"),
                 (trigger + 100, trigger + 9_000_000, "skew")]
        for left, right, problem in cases:
            with self.subTest(problem=problem):
                stereo = self.fake_stereo(FakeRequest(left), FakeRequest(right))
                with patch("recorder.stereo.boot_ns", return_value=trigger):
                    with self.assertRaisesRegex(RuntimeError, problem):
                        stereo.read(Event())
        stereo = self.fake_stereo(FakeRequest(trigger), None)
        with self.assertRaisesRegex(RuntimeError, "without a GPIO pulse"):
            stereo.check_quiet(Event(), 0)

    def test_stereo_times_out_when_second_camera_misses_the_pulse(self):
        trigger = boot_ns()
        left = FakeRequest(trigger + 1300)
        stereo = self.fake_stereo(left, None)
        with patch("recorder.stereo.boot_ns", return_value=trigger), patch(
                "recorder.stereo.FRAME_TIMEOUT", 0.015):
            with self.assertRaisesRegex(TimeoutError, "Right camera missed"):
                stereo.read(Event())
        self.assertTrue(left.released)

    def test_stereo_rejects_changed_or_mismatched_exposure(self):
        trigger = boot_ns()
        for left, right in ((2500, 2400), (2400, 2400)):
            stereo = self.fake_stereo(FakeRequest(trigger + 700, left), FakeRequest(trigger + 900, right))
            with patch("recorder.stereo.boot_ns", return_value=trigger):
                with self.assertRaisesRegex(RuntimeError, "Triggered exposure mismatch"):
                    stereo.read(Event())
        stereo.armed = False
        with self.assertRaisesRegex(RuntimeError, "not verified"):
            stereo.read(Event())

    def test_controls_must_match_before_a_trigger_can_be_armed(self):
        stereo = self.fake_stereo()
        fake = [FakeRequest(0, 1800)] * 5 + [FakeRequest(0, 1796)] * 2
        right = [FakeRequest(0, 2500)] * 5 + [FakeRequest(0, 1796)] * 2
        for camera, frames in zip(stereo.cameras, (fake, right)):
            camera.set_controls = Mock()
            camera.wait = Mock(side_effect=frames)
        with patch("recorder.stereo.trigger_mode") as toggle, patch.object(stereo, "check_quiet", return_value=True):
            self.assertTrue(stereo.set_exposure(1800, Event()))
        for camera in stereo.cameras:
            camera.set_controls.assert_called_once_with({"ExposureTime": 1800, "AnalogueGain": 4})
            self.assertEqual(camera.wait.call_count, 7)
        self.assertEqual(stereo.applied, (1796, 4.0))
        self.assertEqual([call.args[2] for call in toggle.call_args_list], [True, True])
        self.assertEqual(stereo.gpio.writes, [])
        self.assertTrue(stereo.armed)

    def test_manual_settings_persist_and_auto_meters_both_views(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"stereo": FakeConfig(), "imu": FakeConfig()}
            app = RecorderApp(config, root)
            app.select_menu("Viewfinder")
            app.selected = 5
            app.input("press")
            self.assertEqual(app.capture_configs(("stereo",))["stereo"].exposure_us, 2500)
            self.assertTrue(app.capture_configs(("stereo",))["stereo"].auto_exposure)
            self.assertFalse(RecorderApp(config, root).settings.manual)
            self.assertTrue(app.recording_manual)
            self.assertNotIn("Settings", RecorderApp(config, root).choices())
            app.selected = 6
            app.input("press")
            with patch("recorder.app.Session") as worker:
                session = worker.return_value
                session.folder = None
                app.camera_layout = CameraLayout.VERTICAL
                app.select_menu("Manual exposure")
                self.assertEqual(app.page, "exposure")
                self.assertFalse(worker.call_args.args[0]["stereo"].auto_exposure)
                self.assertEqual(worker.call_args.kwargs["preview_size"], PREVIEW_STREAM_SIZE)
                self.assertEqual(app.exposure_zoom, 1)
                self.assertEqual(app.selected, ExposureControl.SHUTTER)
                app.input("up")
                session.set_exposure.assert_not_called()
                app.input("press")
                app.input("left")
                with patch("recorder.app.time.monotonic", side_effect=(0.0, 0.36, 0.4, 0.8)):
                    app.input("up")
                    self.assertEqual(app.slider_value, 2600)
                    app.update_joystick(Reading(512, 100, False))
                    self.assertEqual(app.slider_value, 2700)
                    app.update_joystick(Reading(512, 512, False))
                    app.update_joystick(Reading(512, 100, False))
                    self.assertEqual(app.slider_value, 2700)
                app.input("press")
                self.assertFalse(app.exposure_dragging)
                self.assertEqual(app.page, "exposure")
                self.assertEqual(app.settings.exposure_us, 2500)

                app.input("right")
                app.input("down")
                app.input("down")
                self.assertEqual(app.selected, ExposureControl.ZOOM_IN)
                for zoom in range(2, 11):
                    app.input("press")
                    self.assertEqual(app.exposure_zoom, zoom)
                app.input("press")
                self.assertEqual(app.exposure_zoom, 10)
                app.input("up")
                app.input("up")
                app.input("press")
                self.assertEqual(app.exposure_zoom, 9)
                app.input("down")
                app.input("press")
                self.assertEqual(app.exposure_zoom, 1)
                app.input("down")
                app.input("press")
                self.assertEqual(app.exposure_zoom, 2)
                app.input("down")
                self.assertEqual(app.selected, ExposureControl.LAYOUT)
                for layout in (CameraLayout.HORIZONTAL, CameraLayout.VERTICAL, CameraLayout.HORIZONTAL):
                    app.input("press")
                    self.assertEqual(app.camera_layout, layout)
                    self.assertEqual(app.selected, ExposureControl.LAYOUT)
                    self.assertEqual(app.exposure_zoom, 2)
                worker.assert_called_once()
                session.set_exposure.assert_has_calls([call(2600), call(2700)])
                self.assertEqual(session.set_exposure.call_count, 2)

                app.input("up")
                self.assertEqual(app.selected, ExposureControl.SHUTTER)
                app.input("press")
                app.input("down")
                app.input("left")
                self.assertEqual(app.slider_value, 2600)
                app.input("press")
                app.input("down")
                for _ in range(4):
                    app.input("right")
                self.assertEqual(app.selected, ExposureControl.SAVE)
                app.input("press")
                self.assertEqual(app.page, "menu")
                self.assertEqual(app.choices()[app.selected], "Manual exposure")
                session.stop.assert_called_once()
            self.assertEqual(ExposureSettings.load(root / ".exposure.json", 2500),
                             ExposureSettings(False, 2600, True))
        self.assertEqual(metered_exposure(1400, 50, 174), 1400)
        self.assertGreater(metered_exposure(1400, 50, 50), 1400)
        self.assertLess(metered_exposure(1400, 220, 220), 1400)

    def test_viewfinder_uses_saved_shutter_and_reports_applied_mode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            configs = {"stereo": FakeConfig(), "imu": FakeConfig()}
            for manual in (True, False):
                ExposureSettings(manual, 1200).save(root / ".exposure.json")
                app = RecorderApp(configs, root)
                app.select_menu("Viewfinder")
                with patch("recorder.app.Session") as worker:
                    session = worker.return_value
                    session.folder = None
                    session.stop_deadline = None
                    session.snapshot.return_value = None
                    session.camera_status = (1200, 1196, 4) if manual else (2000, 1996, 4)
                    app.input("press")
                    camera = worker.call_args.args[0]["stereo"]
                    self.assertEqual(camera.exposure_us, 1200)
                    self.assertEqual(camera.auto_exposure, not manual)
                    session.configurations = {"stereo": camera}
                    display = Mock()
                    app.draw(display, "/dev/ttyUSB0")
                    self.assertEqual(display.preview.call_args.args[3],
                                     "Manual exposure  |  1,196 us" if manual else "Auto exposure  |  1,996 us")
                    self.assertEqual(display.preview.call_args.kwargs["actions"], ["Reset pose", "Layout", "Back"])
                    app.input("right")
                    app.input("right")
                    app.input("press")
                    self.assertEqual(app.page, "viewfinder")
                    worker.assert_called_once()

    def test_viewfinder_configures_manual_trigger_and_keeps_the_last_shot(self):
        with TemporaryDirectory() as directory, patch("recorder.app.Session") as session_factory:
            config = {"stereo": FakeConfig(), "imu": ImuConfig(1, 0x68, 4)}
            app = RecorderApp(config, Path(directory))
            app.select_menu("Viewfinder")
            self.assertEqual(app.choices(), ["Start", "[x] Left camera", "[x] Right camera", "[x] IMU",
                                             "[ ] Manual trigger",
                                             "Exposure  |  Manual 2,500 us", "Back"])
            for index in (1, 4):
                app.selected = index
                app.input("press")
            app.selected = 0
            app.input("press")
            session = session_factory.return_value
            session.folder = session.stop_deadline = session.trigger_result = session.camera_status = None
            session.trigger_pending = False
            session.rates = {"stereo": 0.0, "imu": 40.0}
            configs = session_factory.call_args.args[0]
            self.assertEqual(configs["imu"], config["imu"])
            self.assertTrue(configs["stereo"].single_shot)
            session.show.assert_called_once_with(["stereo", "imu"])
            self.assertEqual(app.choices(), ["Trigger", "Reset pose", "Layout", "Back"])
            frames = bytes([80]) * THUMB_BYTES * 2
            session.snapshot.side_effect = {"stereo": frames, "imu": IDENTITY}.get
            screen = Mock()
            app.draw(screen, "USB")
            self.assertIsNone(screen.preview.call_args.args[1])
            self.assertEqual(screen.preview.call_args.kwargs["sides"], (1,))
            self.assertEqual(screen.preview.call_args.kwargs["rates"], (None, 0.0, 40.0))
            app.input("press")
            session.fire_trigger.assert_called_once()
            session.trigger_result = (1, 1000)
            app.draw(screen, "USB")
            self.assertEqual(screen.preview.call_args.args[1], frames)
            session.snapshot.side_effect = lambda name: IDENTITY if name == "imu" else None
            app.draw(screen, "USB")
            self.assertEqual(screen.preview.call_args.args[1], frames)
            app.input("right")
            app.input("press")
            session.reset_pose.assert_called_once()
            app.input("right")
            app.input("press")
            self.assertEqual(app.camera_layout, CameraLayout.VERTICAL)
            session.stop.assert_not_called()
            app.draw(screen, "USB")
            self.assertEqual(screen.preview.call_args.args[1], frames)
            self.assertEqual(screen.preview.call_args.kwargs["layout"], CameraLayout.VERTICAL)
            app.input("down")
            app.input("press")
            session.stop.assert_called_once()
            self.assertEqual(app.page, "viewfinder")
            self.assertIn("[ ] Left camera", app.choices())

    def test_viewfinder_requires_a_camera_or_imu(self):
        with TemporaryDirectory() as directory, patch("recorder.app.Session") as session_factory:
            app = RecorderApp({"stereo": FakeConfig()}, Path(directory))
            app.select_menu("Viewfinder")
            for index in (1, 2, 3):
                app.selected = index
                app.input("press")
            app.selected = 0
            app.input("press")
            self.assertEqual(app.status(), "Enable a camera or the IMU")
            session_factory.assert_not_called()

    def test_viewfinder_lcd_rate_counts_completed_panel_transfers(self):
        with TemporaryDirectory() as directory:
            app = RecorderApp({"stereo": FakeConfig()}, Path(directory))
            app.open("viewfinder_live")
            app.viewfinder_enabled["IMU"] = False
            app.session = SimpleNamespace(folder=None, stop_deadline=None, started=True, camera_status=None,
                                          snapshot=lambda name: None, rates={"stereo": 12.2})
            screen = Mock()
            panel = SimpleNamespace(buffer=Mock(), update=Mock())
            panel.buffer.tobytes.side_effect = (b"first", b"first", b"new")
            with patch.object(app, "update_storage"), patch(
                    "recorder.app.time.monotonic", side_effect=(0, 0.5, 1.25)):
                for _ in range(3):
                    app.render(screen, panel, "USB", None)
            self.assertEqual(panel.update.call_count, 2)
            self.assertEqual(screen.preview.call_args.kwargs["rates"], (0.8, 12.2, None))

    def test_viewfinder_meters_sensor_luma_only_in_auto(self):
        for auto in (False, True):
            with self.subTest(auto=auto):
                config = FakeConfig(exposure_us=1200, auto_exposure=auto)
                config.fps = 12
                stop, gate, show = Event(), Event(), Event()
                gate.set()
                show.set()
                camera = Mock(requested_exposure=1200, applied=(1196, 4))
                plane = np.full((200, 320), 35, dtype=np.uint8)
                thumb = bytes(THUMB_BYTES)
                calls = []

                def read_pair(*, luma):
                    calls.append(luma)
                    if len(calls) == 3:
                        stop.set()
                    return StereoPair(1, (1500, 2500), (), (thumb, thumb), (plane, plane) if luma else ())

                camera.read.side_effect = lambda _stop, **options: read_pair(luma=options["luma"])
                with patch("recorder.workers.Stereo") as stereo, patch(
                        "recorder.workers.time.monotonic", side_effect=count(0, 0.6)):
                    stereo.return_value.__enter__.return_value = camera
                    stereo_loop(config, None, epoch_anchor(), stop, gate, Mock(), show,
                                CONTEXT.Array("B", THUMB_BYTES * 2),
                                StereoCommands(CONTEXT.Value("i", 1200), None))
                self.assertEqual(any(calls), auto)
                if auto:
                    camera.set_exposure.assert_called_with(2400, stop)
                else:
                    camera.set_exposure.assert_not_called()

    def test_recording_meters_without_preview_and_logs_applied_changes(self):
        for auto in (False, True):
            with self.subTest(auto=auto), TemporaryDirectory() as directory:
                config = StereoConfig(Path("trigger"), (0, 1), (10, 11), 0, 23, 30, 2, 1200, 4, auto)
                stop, gate = Event(), Event()
                gate.set()
                channel = Mock()
                camera = Mock(requested_exposure=1200, applied=(1196, 4.0))
                camera.raw_config = {"format": "Y10", "size": (4, 2), "stride": 8}
                plane = np.full((200, 320), 35, dtype=np.uint8)
                raw_frame = np.zeros((2, 8), dtype=np.uint8)
                captures = []

                def read_pair(_stop, *, raw, preview, luma, preview_size):
                    self.assertTrue(raw)
                    self.assertFalse(preview)
                    self.assertEqual(preview_size, THUMBNAIL)
                    captures.append((camera.applied[0], luma))
                    if len(captures) == 4:
                        stop.set()
                    timestamp = len(captures) * 40_000_000
                    frames = (raw_frame, raw_frame)
                    return StereoPair(timestamp, (timestamp + 100, timestamp + 200), frames, (),
                                      (plane, plane) if luma else ())

                def apply(shutter, _stop):
                    camera.requested_exposure = shutter
                    camera.applied = (shutter - 4, 4.0)
                    return True

                camera.read.side_effect = read_pair
                camera.set_exposure.side_effect = apply
                folder = Path(directory)
                anchor = epoch_anchor()
                with patch("recorder.workers.Stereo") as stereo, patch(
                        "recorder.workers.time.monotonic", side_effect=count(0, 0.4)):
                    stereo.return_value.__enter__.return_value = camera
                    result = stereo_loop(config, folder, anchor, stop, gate, channel, Event(), None, None)

                self.assertEqual(result["pairs"], 4)
                self.assertEqual(result["fps"], 25.0)
                self.assertEqual(result["exposure_us"], 1196)
                self.assertGreater((folder / "stereo.bin").stat().st_size, 0)
                exposure_messages = [call.args[0][1] for call in channel.send.call_args_list
                                     if call.args[0][0] == "exposure"]
                self.assertEqual(exposure_messages, [(1200, 1196, 4.0)])
                if auto:
                    self.assertEqual(captures[:2], [(1196, False), (1196, True)])
                    self.assertEqual(captures[2][0], 2396)
                    self.assertEqual(result["exposure_changes"],
                                     [{"pair": 3, "exposure_us": 2396, "analogue_gain": 4.0}])
                else:
                    self.assertEqual(captures, [(1196, False)] * 4)
                    self.assertEqual(result["exposure_changes"], [])
                    camera.set_exposure.assert_not_called()

    def test_trigger_worker_only_reads_on_requested_pulse(self):
        stop, gate, fire = Event(), Event(), Event()
        gate.set()
        config = FakeConfig(single_shot=True)
        preview = CONTEXT.Array("B", THUMB_BYTES * 2)
        controls = StereoCommands(CONTEXT.Value("i", 2500), fire)
        camera = Mock(requested_exposure=2500, applied=(2496, 4))
        camera.start = Mock(return_value=True)
        camera.check_quiet = Mock(return_value=True)
        camera.read = Mock(return_value=StereoPair(1, (1500, 2500), (), (bytes(THUMB_BYTES),) * 2))
        armed, exposed = Event(), Event()

        def status(event):
            kind, _ = event
            if kind == "started":
                armed.set()
            elif kind == "pulse":
                exposed.set()

        channel = SimpleNamespace(send=status)
        with patch("recorder.workers.Stereo") as stereo:
            stereo.return_value.__enter__.return_value = camera
            worker = Thread(target=stereo_loop, args=(config, None, epoch_anchor(), stop, gate,
                                                     channel, Event(), preview, controls))
            worker.start()
            try:
                self.assertTrue(armed.wait(2))
                time.sleep(0.08)
                camera.read.assert_not_called()
                fire.set()
                self.assertTrue(exposed.wait(2))
                time.sleep(0.08)
                camera.read.assert_called_once_with(stop, raw=False, preview=True, luma=False, preview_size=THUMBNAIL)
            finally:
                stop.set()
                worker.join(2)
        self.assertFalse(worker.is_alive())

    def test_legacy_export_uses_date_and_reports_byte_progress(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "20261104T130012Z-a1b2c3d4"
            source.mkdir()
            mount_path = base / "usb"
            mount_path.mkdir()
            (source / "stereo.bin").write_bytes(bytes(2 * 1024**2))
            (source / "quaternion.csv").write_text("quaternions")
            timestamp = 1793797212
            (source / "session.json").write_text(json.dumps({"clock_anchor": {"epoch_ns": timestamp * 10**9}}))
            mount = UsbMount(mount_path, "/dev/test", mount_path.stat().st_dev, "ext4")
            changes = []
            with patch("recorder.export.usb_mounts", return_value=[mount]):
                result = Path(export_recording(source, mount, lambda done, total: changes.append((done, total))))
            self.assertEqual(result.name, date_name(timestamp))
            total = sum((source / name).stat().st_size for name in FILES)
            self.assertEqual(changes[0], (0, total))
            self.assertEqual(changes[-1], (total, total))
            self.assertTrue(any(0 < done < total for done, _ in changes))

    def test_vendor_register_error_checks_stdout_even_after_exit_zero(self):
        result = type("Result", (), {
            "returncode": 0, "stdout": "Failed to write register index 0", "stderr": ""
        })()
        with patch("recorder.stereo.subprocess.run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "Failed to write register"):
                trigger_mode(Path("trigger"), 10, True)

    def test_stereo_binary_preserves_original_record_layout(self):
        stream = io.BytesIO()
        writer = StereoWriter(stream, {"format": "R10", "size": (2, 2), "stride": 4}, 100)
        left = np.arange(8, dtype=np.uint8).reshape(2, 4)
        right = left + 10
        writer.write(StereoPair(1, (2, 3), (left, right), ()))
        stream.seek(0)
        length, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))
        self.assertEqual(header["shape"], [2, 4])
        self.assertEqual(header["frame_bytes"], 8)
        self.assertEqual(STEREO_TIMES.unpack(stream.read(24)), (101, 102, 103))
        self.assertEqual(stream.read(), left.tobytes() + right.tobytes())

    def test_imu_recovers_fifo_overflow_and_timestamps_decoded_quaternion(self):
        imu = Imu(ImuConfig(1, 0x68, 4))
        imu.packet_size = 42
        imu.driver = Mock()
        imu.driver.get_FIFO_count.side_effect = [1024, 85]
        imu.driver.DMP_get_quaternion.return_value = Mock(w=1.0, x=0.0, y=0.0, z=0.0)
        with patch("recorder.imu.boot_ns", return_value=123456789):
            self.assertEqual(imu.read(Event()), (123456789, (1.0, 0.0, 0.0, 0.0)))
        imu.driver.reset_FIFO.assert_called_once()
        imu.driver.get_FIFO_bytes.assert_called_once_with(42)
        self.assertEqual(imu.overflows, 1)
        self.assertEqual(imu.max_pending, 2)

    def test_raw_imu_reads_scaled_accel_and_gyro_in_one_burst(self):
        bus = Mock()
        bus.read_i2c_block_data.return_value = list(struct.pack(">7h", 8192, -16384, 0, 0, 131, -262, 393))
        smbus = SimpleNamespace(SMBus=Mock(return_value=bus))
        with patch.dict("sys.modules", {"smbus": smbus}), patch("recorder.imu.time.sleep"), patch(
                "recorder.imu.time.monotonic", return_value=1), patch("recorder.imu.boot_ns", return_value=4321):
            with RawImu(ImuConfig(1, 0x68, 4)) as imu:
                stamp, accel, gyro = imu.read(Mock(wait=Mock(return_value=False)))
        self.assertEqual(stamp, 4321)
        self.assertEqual(accel, (STANDARD_GRAVITY / 2, -STANDARD_GRAVITY, 0.0))
        self.assertEqual(gyro, (radians(1), radians(-2), radians(3)))
        smbus.SMBus.assert_called_once_with(1)
        bus.read_i2c_block_data.assert_called_once_with(0x68, 0x3B, 14)
        bus.close.assert_called_once()

    def test_upright_calibration_rejects_motion_and_corrects_stable_sensor_bias(self):
        accel = (0.36, -0.52, 10.95)
        gyro = (0.19, -0.17, 0.12)
        moving = [(index % 2, *accel[1:], *gyro) for index in range(100)]
        flat = [(STANDARD_GRAVITY, 0.0, 0.0, *gyro)] * 100
        self.assertIn("Motion", fit_upright(moving)[1])
        self.assertIn("+Z up", fit_upright(flat)[1])
        config = ImuConfig(1, 0x68, 4)
        stop, gate = Event(), Event()
        gate.set()
        channel = Mock()
        samples = [(index, sample[:3], sample[3:])
                   for index, sample in enumerate(moving + [(*accel, *gyro)] * 100)]
        with patch("recorder.workers.RawImu") as factory:
            factory.return_value.__enter__.return_value.read.side_effect = samples
            result = imu_calibration_loop(config, None, epoch_anchor(), stop, gate, channel, None, None, None, None)
        with TemporaryDirectory() as directory:
            app = RecorderApp({"stereo": FakeConfig(), "imu": config}, Path(directory))
            self.assertIn("not calibrated", app.calibration_label)
            app.open("imu_calibration")
            app.session = SimpleNamespace(poll=Mock(), finished=True, error=None, saved=None,
                                          workers={"imu_calibration": SimpleNamespace(result=result)})
            app.poll()
            calibration = ImuCalibration.load(app.calibration_path, config)
            self.assertEqual(app.imu_calibration, calibration)
            self.assertEqual(app.status(), "IMU calibration saved")
            self.assertEqual(app.choices()[app.selected], "Calibrate IMU  |  calibrated")
            self.assertEqual(calibration.correct(accel, gyro), ((0.0, 0.0, STANDARD_GRAVITY), ZERO))

    def test_upright_calibration_keeps_a_tilted_lift_from_moving_backwards(self):
        accel_bias, gyro_bias = (0.36, -0.52, 1.2), (0.19, -0.17, 0.12)
        still = (*accel_bias[:2], STANDARD_GRAVITY + accel_bias[2], *gyro_bias)
        calibration, _ = fit_upright([still] * 100)
        estimator = InertialPose()
        pitch = 0.0
        for sample in range(451):
            rate = 0.8 if 50 < sample <= 110 else 0.0
            upward_acceleration = 2.5 if 50 < sample <= 80 else -2.5 if 80 < sample <= 110 else 0.0
            pitch += rate * 0.01
            actual_rotation = (cos(pitch / 2), 0.0, sin(pitch / 2), 0.0)
            acceleration = rotate(conjugate(actual_rotation), (0.0, 0.0, STANDARD_GRAVITY + upward_acceleration))
            measured = tuple(value + bias for value, bias in zip(acceleration, accel_bias))
            gyro = (gyro_bias[0], gyro_bias[1] + rate, gyro_bias[2])
            result = estimator.update(sample * 10_000_000, *calibration.correct(measured, gyro))
            if sample == 50:
                np.testing.assert_allclose(result[4:], ZERO, atol=1e-6)
            if sample == 250:
                settled = result[4:]
        self.assertGreater(result[6], 0.1)
        self.assertAlmostEqual(result[4], 0.0, delta=0.01)
        np.testing.assert_allclose(result[4:], settled, atol=1e-6)

    def test_raw_viewfinder_moves_rotates_and_resets_at_current_attitude(self):
        stop, gate, show, reset = Event(), Event(), Event(), Event()
        gate.set()
        show.set()
        display = CONTEXT.Array("d", 7)
        channel = Mock()
        accel = (0.0, 0.0, STANDARD_GRAVITY)

        def samples():
            for index in range(50):
                yield (index * 10_000_000, accel, ZERO)
            self.assertEqual(tuple(display[:]), (*IDENTITY, *ZERO))
            for index in range(50, 100):
                yield (index * 10_000_000, (2.0, *accel[1:]), (0.0, 0.0, 1.0))
            self.assertGreater(display[3], 0.20)
            self.assertGreater(display[4], 0.18)
            reset.set()
            yield (1_000_000_000, accel, ZERO)
            np.testing.assert_allclose(tuple(display[:]), (*IDENTITY, *ZERO), atol=1e-10)
            self.assertFalse(reset.is_set())
            yield (1_010_000_000, accel, ZERO)
            np.testing.assert_allclose(tuple(display[:]), (*IDENTITY, *ZERO), atol=1e-10)
            yield None

        with patch("recorder.workers.RawImu") as factory:
            factory.return_value.__enter__.return_value.read.side_effect = samples()
            config = ImuConfig(1, 0x68, 4, ImuCalibration(ZERO, ZERO))
            raw_imu_loop(config, None, epoch_anchor(), stop, gate, channel, show, display, reset)
        self.assertEqual([call.args[0][0] for call in channel.send.call_args_list], ["ready", "started"])

    def test_dmp_viewfinder_reset_offsets_only_the_preview_quaternion(self):
        stop, gate, show, reset = Event(), Event(), Event(), Event()
        gate.set()
        show.set()
        display = CONTEXT.Array("d", 4)
        pitch = (cos(0.3), 0.0, sin(0.3), 0.0)
        yaw = (cos(0.5), 0.0, 0.0, sin(0.5))

        def samples():
            yield (1, pitch)
            self.assertEqual(tuple(display[:]), pitch)
            reset.set()
            yield (2, pitch)
            np.testing.assert_allclose(tuple(display[:]), IDENTITY, atol=1e-10)
            yield (3, multiply(pitch, yaw))
            np.testing.assert_allclose(tuple(display[:]), yaw, atol=1e-10)
            yield None

        with patch("recorder.workers.Imu") as factory:
            factory.return_value.__enter__.return_value.read.side_effect = samples()
            imu_loop(ImuConfig(1, 0x68, 4), None, epoch_anchor(), stop, gate, Mock(), show, display, reset)

    def test_serial_joystick_with_fragmented_packets(self):
        master, slave = pty.openpty()
        try:
            with Joystick(os.ttyname(slave)) as joystick:
                deadline = time.monotonic() + 4
                while joystick.device is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertIsNotNone(joystick.device)
                os.write(master, b"500,51")
                time.sleep(0.15)
                os.write(master, b"2,0\n500,123,0\n500,512,1\n")
                events = []
                while len(events) < 2 and time.monotonic() < deadline:
                    events.extend(joystick.actions())
                    time.sleep(0.01)
                self.assertEqual(events, ["up", "press"])
        finally:
            os.close(slave)
            os.close(master)

    def test_joystick_edges_and_display_render(self):
        nav = Navigation()
        self.assertIsNone(parse_packet(b"garbage"))
        self.assertIsNone(nav.update(parse_packet(b"400,512,0")))
        self.assertEqual(nav.update(parse_packet(b"600,100,0")), "up")
        self.assertIsNone(nav.update(parse_packet(b"600,100,0")))
        self.assertIsNone(nav.update(parse_packet(b"600,512,0")))
        self.assertEqual(nav.update(parse_packet(b"600,900,0")), "down")
        self.assertEqual(nav.update(parse_packet(b"600,900,1")), "press")
        self.assertIsNone(nav.update(parse_packet(b"600,900,1")))
        self.assertIsNone(nav.update(parse_packet(b"512,512,0")))
        self.assertEqual(nav.update(parse_packet(b"1023,512,0")), "left")
        self.assertIsNone(nav.update(parse_packet(b"512,512,0")))
        self.assertEqual(nav.update(parse_packet(b"0,512,0")), "right")
        image = Image.new("RGB", (320, 240))
        screen = Screen(image)
        with patch.object(screen.draw, "text", wraps=screen.draw.text) as draw_text:
            screen.preview("Camera + IMU", bytes([180]) * THUMB_BYTES * 2, (1, 0, 0, 0), "",
                           actions=("Trigger", "Reset pose", "Layout", "Back"), rates=(12.0, 11.9, 39.8))
        rendered_text = [call.args[1] for call in draw_text.call_args_list]
        for label in ("LCD 12.0 FPS", "Stereo 11.9 Hz", "IMU 39.8 Hz", "Reset pose", "Layout"):
            self.assertIn(label, rendered_text)
        self.assertFalse(any(label.startswith(("w ", "y ")) for label in rendered_text))
        self.assertEqual(image.getpixel((100, 100)), (180, 180, 180))
        self.assertEqual(image.getpixel((240, 100)), (180, 180, 180))
        badge = image.crop((242, 155, 286, 199))
        self.assertIn(ImageColor.getrgb(PANEL), badge.getdata())
        blue = ImageColor.getrgb(AXES[2][2])
        self.assertLess(np.abs(np.asarray(badge, dtype=np.int16) - blue).sum(axis=2).min(), 20)

        with patch.object(screen.draw, "text", wraps=screen.draw.text) as draw_text:
            screen.preview("Camera + IMU", bytes([180]) * THUMB_BYTES * 2, (1, 0, 0, 0), "",
                           actions=("Reset pose", "Layout", "Back"), rates=(12.0, 11.9, 39.8),
                           layout=CameraLayout.VERTICAL)
        rendered_text = [call.args[1] for call in draw_text.call_args_list]
        for label in ("LCD 12.0 FPS", "Stereo 11.9 Hz", "IMU 39.8 Hz"):
            self.assertIn(label, rendered_text)
        self.assertFalse(any(label.startswith(("w ", "y ")) for label in rendered_text))
        for y in (37, 56, 75):
            self.assertEqual(image.getpixel((309, y + 8)), ImageColor.getrgb(PANEL))
            self.assertEqual(image.getpixel((199, y)), ImageColor.getrgb(BACKGROUND))
        badge = image.crop((220, 93, 292, 165))
        self.assertIn(ImageColor.getrgb(PANEL), badge.getdata())
        self.assertLess(np.abs(np.asarray(badge, dtype=np.int16) - blue).sum(axis=2).min(), 20)

        frames = bytes([35]) * THUMB_BYTES + bytes([160]) * THUMB_BYTES
        screen.preview("View right cam", frames, None, "", sides=(1,))
        self.assertEqual(image.getpixel((160, 110)), (160, 160, 160))
        screen.export_progress("2026-12-06_12-14-30.012", 512, 1024)
        self.assertNotEqual(image.getpixel((50, 130)), image.getpixel((220, 130)))
        screen.menu("Stereo recorder", ["Viewfinder", "Power off Pi"], 0)
        self.assertGreater(len(image.getcolors(maxcolors=WIDTH * HEIGHT)), 3)

    def test_manual_exposure_zoom_crops_both_previews_at_the_center(self):
        width, height = PREVIEW_STREAM_SIZE
        left = np.full((height, width), 35, dtype=np.uint8)
        right = np.full((height, width), 160, dtype=np.uint8)
        left[90:110, 144:176] = 70
        right[90:110, 144:176] = 210
        frames = left.tobytes() + right.tobytes()
        image = Image.new("RGB", (WIDTH, HEIGHT))
        screen = Screen(image)
        with patch.object(screen, "text", wraps=screen.text) as text:
            screen.exposure(frames, 1800, (1800, 1796, 4), "", zoom=1, layout=CameraLayout.HORIZONTAL,
                            selected=ExposureControl.SHUTTER, dragging=True)
            self.assertTrue(all(call.args[1].isascii() for call in text.call_args_list))
        self.assertEqual(image.getpixel((0, 34)), (35,) * 3)
        self.assertEqual(image.getpixel((159, 133)), (35,) * 3)
        self.assertEqual(image.getpixel((160, 34)), (160,) * 3)
        self.assertEqual(image.getpixel((319, 133)), (160,) * 3)
        self.assertEqual(image.getpixel((100, 181)), ImageColor.getrgb(DRAG_COLOR))

        screen.exposure(frames, 1800, (1800, 1796, 4), "", zoom=10, layout=CameraLayout.VERTICAL,
                        selected=ExposureControl.SHUTTER, dragging=False)
        self.assertEqual(image.crop((20, 35, 172, 110)).getextrema(), ((70, 70),) * 3)
        self.assertEqual(image.crop((20, 150, 172, 225)).getextrema(), ((210, 210),) * 3)
        self.assertEqual(image.getpixel((212, 170)), ImageColor.getrgb(ACCENT))



if __name__ == "__main__":
    unittest.main()
