from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageColor

from recorder.app import RecorderApp
from recorder.camera_layout import CameraLayout
from recorder.display import ACCENT, PANEL, Screen
from recorder.local_slam import (FRAME_BYTES, FRAME_SIZE, LEFT_FRAME_BYTES, LOST, READY, TRACKING, LocalSlam,
                                 Features, SlamCalibration, StereoMap, draw_cube, rotation_step, slam_capture)
from recorder.session import CONTEXT
from recorder.stereo import StereoPair
from recorder.stereo_geometry import PinholeStereo


def scene():
    """Unique textured patches spread between near and far stereo planes."""
    rng = np.random.default_rng(66)
    patches = []
    for y in range(30, 180, 24):
        for x in range(30, 295, 28):
            depth = rng.uniform(0.6, 2.8)
            patch = rng.integers(10, 230, (19, 19), dtype=np.uint8)
            patches.append((x, y, depth, patch))
    return patches


def frame(patches, camera_x, focal):
    width, height = FRAME_SIZE
    image = np.full((height, width), 29, dtype=np.uint8)
    for x, y, depth, pixels in patches:
        x = round(x - camera_x * focal / depth)
        if 10 <= x < width - 10:
            image[y-9:y+10, x-9:x+10] = pixels
    return image


class LocalSlamTests(unittest.TestCase):
    def test_tracker_recovers_translation_and_relocalizes_after_occlusion(self):
        calibration = SlamCalibration()
        tracker = StereoMap(calibration, np)
        patches = scene()

        def stereo(position):
            return (frame(patches, position, calibration.focal),
                    frame(patches, position + calibration.baseline_m, calibration.focal))

        left, right = stereo(0)
        reference = tracker.landmarks(tracker.detector.extract(left), right)
        self.assertIsNotNone(reference)
        tracker.set_origin(reference, np.eye(3))
        before = draw_cube(left, tracker)
        for position in (0.045, 0.09, 0.135, 0.18, 0.225):
            left, right = stereo(position)
            self.assertGreaterEqual(tracker.track(tracker.detector.extract(left), right, np.eye(3)), 14)
        self.assertAlmostEqual(float(tracker.center[0]), 0.225, delta=0.045)
        self.assertGreaterEqual(len(tracker.keyframes), 1)
        self.assertNotEqual(before.tobytes(), draw_cube(left, tracker).tobytes())

        blank = np.zeros_like(left)
        self.assertEqual(tracker.track(tracker.detector.extract(blank), blank, np.eye(3)), 0)
        left, right = stereo(0.18)
        self.assertGreaterEqual(tracker.track(tracker.detector.extract(left), right, np.eye(3)), 14)

    def test_pose_fit_for_orbit_keeps_cube_fixed_in_world(self):
        tracker = StereoMap(SlamCalibration(), np)
        rng = np.random.default_rng(8)
        points = rng.uniform((-1.1, -0.8, 1.1), (1.1, 0.8, 3.8), (110, 3))
        center = np.array((0.26, -0.07, 0.20))
        rotation = rotation_step(np.array((0.03, 0.29, -0.04)), np)
        pixels, _ = tracker.project(points, rotation, center)
        pixels[:12] += (65, -45)
        fitted = tracker.fit_pose(points, pixels, np.eye(3), np.zeros(3))
        self.assertIsNotNone(fitted)
        estimate, estimated_center, inliers = fitted
        self.assertGreater(inliers, 85)
        np.testing.assert_allclose(estimated_center, center, atol=0.03)
        np.testing.assert_allclose(estimate, rotation, atol=0.02)

    def test_calibrated_landmarks_use_saved_projection_and_disparity_offset(self):
        geometry = PinholeStereo((270, 265), (138, 103), 3, 27)
        tracker = StereoMap(SlamCalibration(), np, geometry)
        u, v = np.meshgrid(np.arange(50, 270, 30), np.arange(35, 165, 25))
        points = np.column_stack((u.ravel(), v.ravel()))
        expected_z = 1.5
        disparity = geometry.depth_factor / expected_z + geometry.disparity_offset
        right = points - (disparity, 0)
        descriptors = np.zeros((len(points), 16), dtype=np.uint8)
        tracker.detector = Mock()
        tracker.detector.extract.return_value = Features(right, descriptors)
        indices = np.arange(len(points))
        tracker.detector.match.return_value = (indices, indices)
        tracker.estimate_stereo_pose = Mock(side_effect=AssertionError("calibrated stereo should use saved pose"))
        keyframe = tracker.landmarks(Features(points, descriptors), None)
        self.assertIsNotNone(keyframe)
        np.testing.assert_allclose(keyframe.points[:, 2], expected_z)
        np.testing.assert_allclose(tracker.project(keyframe.points)[0], points)

    def test_capture_arms_then_runs_in_shared_memory_until_stopped(self):
        config = SimpleNamespace(fps=10)
        calib = SlamCalibration()
        patches = scene()
        left, right = (frame(patches, x, calib.focal) for x in (0, calib.baseline_m))
        start_ns = 2_000_000_000
        count = 0

        def camera_read(stop, *, luma):
            nonlocal count
            count += 1
            timestamp = start_ns + count * 180_000_000
            return StereoPair(timestamp, (timestamp, timestamp), (), (), (left, right))

        pixels = CONTEXT.Array("B", FRAME_BYTES)
        state = CONTEXT.RawArray("i", 4)
        stop, begin = Event(), Event()

        def wait_for_phase(expected):
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                with pixels.get_lock():
                    if state[0] == expected:
                        return
                time.sleep(0.02)
            self.fail(f"SLAM did not reach phase {expected}")

        with patch("recorder.local_slam.Stereo") as camera, patch("recorder.local_slam.AttitudeSamples") as imu:
            device = camera.return_value.__enter__.return_value
            device.start.return_value = True
            device.read.side_effect = camera_read
            imu.return_value.at.return_value = np.eye(3)
            imu.return_value.thread.is_alive.return_value = False
            errors = []

            def run_capture():
                try:
                    slam_capture(config, config, calib, stop, begin, pixels, state)
                except Exception as error:
                    errors.append(error)

            thread = Thread(target=run_capture)
            thread.start()
            try:
                wait_for_phase(READY)
                self.assertFalse(any(pixels.get_obj()))
                begin.set()
                wait_for_phase(TRACKING)
                with pixels.get_lock():
                    self.assertTrue(any(pixels.get_obj()[:LEFT_FRAME_BYTES]))
                    self.assertEqual(bytes(pixels.get_obj()[LEFT_FRAME_BYTES:]), right.tobytes())
            finally:
                stop.set()
                thread.join(4)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            camera.return_value.__exit__.assert_called_once()
            imu.return_value.thread.join.assert_called_once()

    def test_menu_routes_to_local_slam_and_storage_shows_remaining_capacity(self):
        config = SimpleNamespace(exposure_us=2500)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            app = RecorderApp({"stereo": config, "imu": config}, root / "not-created")
            image = Image.new("RGB", (320, 240))
            screen = Screen(image)
            panel = SimpleNamespace(buffer=image, update=Mock())
            with patch("recorder.app.shutil.disk_usage", return_value=SimpleNamespace(free=50, total=100)) as usage:
                app.render(screen, panel, "/dev/ttyUSB0", None)
                usage.assert_called_once_with(root)
            self.assertEqual(image.getpixel((218, 26)), ImageColor.getrgb(ACCENT))
            self.assertEqual(image.getpixel((280, 26)), ImageColor.getrgb(PANEL))
            self.assertNotIn("Local SLAM", app.choices())
            app.select_menu("Extras")
            self.assertIn("Local SLAM", app.choices())
            app.input("press")
            self.assertEqual(app.page, "slam")
            self.assertEqual(app.slam.choices(), ("Start", "Back"))
            app.input("down")
            app.input("press")
            self.assertEqual(app.page, "extras")
            self.assertFalse(app.root.exists())

    def test_tracking_loss_keeps_stop_control_available(self):
        slam = LocalSlam(CONTEXT, SlamCalibration())
        slam.process = Mock()
        slam.phase = LOST
        slam.stop = Mock()
        self.assertEqual(slam.choices(), ("Stop", "Layout"))
        toggle = Mock()
        slam.input("right", Mock(), True, CameraLayout.HORIZONTAL, toggle)
        slam.input("press", Mock(), True, CameraLayout.HORIZONTAL, toggle)
        toggle.assert_called_once()
        slam.stop.assert_not_called()
        slam.input("up", Mock(), True, CameraLayout.VERTICAL, toggle)
        slam.input("press", Mock(), True, CameraLayout.VERTICAL, toggle)
        slam.stop.assert_called_once()
