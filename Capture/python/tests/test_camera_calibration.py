from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from recorder.app import INTRINSICS_LABEL, RecorderApp
from recorder.calibration_files import CalibrationEntry, CalibrationFolder, calibration_entries
from recorder.calibration_worker import CalibrationCapture, Sample, Stage
from recorder.camera_calibration import CameraCalibration
from recorder.camera_layout import CameraLayout
from recorder.display import Screen
from recorder.export import UsbMount, export_calibration
from recorder.intrinsics import (BASELINE_M, FIT_PAIR_LIMIT, LEGACY_BASELINE_M, Board,
                                 BoardDetector, Observations, rectification_maps, sharp_board, solve)
from recorder.stereo import StereoPair
from recorder.session import CONTEXT

try:
    import cv2
except ImportError:
    cv2 = None


def chessboard_corners():
    return np.mgrid[:9, :6].T.reshape(6, 9, 2).astype(np.float32) * 22 + (145, 110)


@dataclass
class TestStereoConfig:
    exposure_us: int = 2000
    auto_exposure: bool = False
    single_shot: bool = False


class CalibrationTests(unittest.TestCase):
    def worker(self, root):
        stereo = SimpleNamespace(luma_size=(640, 400), config=SimpleNamespace(camera_indices=(0, 1)))
        return CalibrationCapture(cv2 or SimpleNamespace(error=RuntimeError), stereo, None, Mock(), None, None, root)

    def sample(self, boards, stamp=100):
        image = np.full((400, 640), 120, np.uint8)
        pair = StereoPair(stamp, (stamp + 10, stamp + 12), (), (), (image, image + 1))
        return Sample(pair, boards, (1200, 4.0))

    def test_confirmation_and_collection_persist_only_matching_pairs(self):
        with TemporaryDirectory() as directory:
            worker = self.worker(Path(directory))
            corners = chessboard_corners()
            good = (Board(corners), Board((corners - (20, 0))[::-1, ::-1]))
            wrong_size = (Board(corners), Board(corners[:, :-1]))
            worker.recent.extend([(5, self.sample(good)), (6, self.sample((None, None))),
                                  (7, self.sample(wrong_size))])
            worker.command("Capture", 6)
            worker.command("Capture", 7)
            self.assertEqual(worker.stage, Stage.FIND_BOARD)
            self.assertEqual(list(Path(directory).iterdir()), [])
            worker.command("Capture", 5)
            self.assertEqual(worker.stage, Stage.CONFIRM)
            worker.command("Confirm", None)
            self.assertEqual(worker.stage, Stage.COLLECT)
            self.assertEqual(worker.observations.board_size, (9, 6))
            np.testing.assert_allclose(worker.observations.pairs[0][1], corners - (20, 0))

            shifted = (Board(corners + (0, 110)), Board(corners + (-20, 110)))
            worker.recent.extend([(8, self.sample(good)), (9, self.sample(wrong_size)),
                                  (10, self.sample(shifted, stamp=200))])
            previous = worker.observations.coverage_percent
            worker.command("Add", 8)
            worker.command("Add", 9)
            self.assertEqual(len(worker.observations.pairs), 1)
            worker.command("Add", 10)
            self.assertEqual(len(worker.observations.pairs), 2)
            self.assertGreater(worker.observations.coverage_percent[0], previous[0])
            worker.command("Done", None)
            self.assertEqual(worker.stage, Stage.COLLECT)

            folder = worker.folder.path
            saved = folder / "pairs" / "000002"
            metadata = json.loads((saved / "pair.json").read_text())
            self.assertEqual(metadata["trigger_ns"], 200)
            self.assertEqual(metadata["sensor_timestamps_ns"], [210, 212])
            with Image.open(saved / "right.png") as image:
                self.assertEqual(image.size, (640, 400))
                self.assertEqual(image.getpixel((0, 0)), 121)
            resumed = CalibrationFolder(folder).load(worker.stereo.config, (640, 400))
            self.assertEqual(len(resumed.pairs), 2)
            np.testing.assert_array_equal(resumed.pairs[1], worker.observations.pairs[1])

    def test_failed_fit_saves_measurements_and_can_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            worker = self.worker(root)
            worker.folder = CalibrationFolder.create(root, (9, 6), (640, 400), (0, 1))
            worker.observations = Observations((9, 6), (640, 400))
            worker.stage = Stage.COLLECT
            corners = chessboard_corners()
            for index in range(8):
                left = Board(corners + (index * 12, 0))
                right = Board(left.corners - (20, 0))
                worker.accept(self.sample((left, right)))
            worker.command("Done", None)
            with patch("recorder.intrinsics.solve", side_effect=ValueError("unstable")), self.assertLogs(level="WARNING"):
                worker.command("Solve", 2.54)
            self.assertEqual(worker.stage, Stage.TILE_SIZE)
            source, = calibration_entries(root, root / "recordings")
            self.assertFalse(source.fitted)
            reopened = CalibrationCapture(worker.cv, worker.stereo, None, Mock(), None, None, root, source)
            reopened.open_source()
            self.assertEqual(reopened.stage, Stage.TILE_SIZE)
            self.assertEqual(reopened.folder.square_cm, 2.54)
            self.assertEqual(len(reopened.observations.pairs), 8)
            reopened.command("More", None)
            self.assertEqual(reopened.stage, Stage.COLLECT)

    def test_auto_capture_requires_unique_sharp_board_in_both_views(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            worker = self.worker(root)
            worker.folder = CalibrationFolder.create(root, (9, 6), (640, 400), (0, 1))
            worker.observations = Observations((9, 6), (640, 400))
            worker.stage = Stage.COLLECT
            worker.command("Auto", None)
            self.assertTrue(worker.automatic)
            corners = chessboard_corners()
            first = self.sample((Board(corners), Board(corners - (20, 0))))
            repeat = self.sample((Board(corners + (14, 0)), Board(corners + (-6, 0))))
            different = self.sample((Board(corners + (60, 0)), Board(corners + (40, 0))))
            with patch("recorder.intrinsics.sharp_board", side_effect=(True, True, True, False, True, True)):
                worker.accept(first, automatic=True)
                worker.accept(repeat, automatic=True)
                worker.accept(different, automatic=True)
                self.assertEqual(len(worker.observations.pairs), 1)
                worker.accept(different, automatic=True)
            self.assertEqual(len(worker.observations.pairs), 2)
            worker.command("Auto", None)
            self.assertFalse(worker.automatic)

    def test_extras_routes_to_new_and_saved_calibrations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            app = RecorderApp({"stereo": TestStereoConfig()}, root / "recordings", calibration_root=root / "calibrations")
            app.camera_calibration.start = Mock()
            app.select_menu("Extras")
            app.selected = app.choices().index(INTRINSICS_LABEL)
            app.input("press")
            self.assertEqual(app.page, "calibrations")
            app.input("press")
            self.assertEqual(app.page, "intrinsics")
            app.camera_calibration.start.assert_called_once_with(TestStereoConfig(), None)

            source = CalibrationEntry(root / "sample", 22, True)
            app.calibration_entries = [source]
            app.open("calibrations", 1)
            app.input("press")
            self.assertEqual(app.page, "calibration_detail")
            app.input("press")
            app.camera_calibration.start.assert_called_with(TestStereoConfig(), source)

    def test_calibration_export_uses_drive_picker_and_returns_to_calibration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            app = RecorderApp({"stereo": TestStereoConfig()}, root / "recordings")
            source = CalibrationEntry(root / "2026-12-09_11-26-53.380", 4, False)
            app.calibration_entries = [source]
            app.open("calibrations", 1)
            app.input("press")
            self.assertEqual(app.choices(), ("Resume calibration", "Export to drive", "Back"))
            drive = UsbMount(root, "/dev/test", root.stat().st_dev, "ext4")
            with patch("recorder.app.usb_mounts", return_value=[drive]), patch(
                    "recorder.app.mount_external_drives", return_value=[]):
                app.input("down")
                app.input("press")
            self.assertEqual(app.page, "drives")
            self.assertEqual(app.export_source, source)
            app.selected = len(app.drives) + 1
            app.input("press")
            self.assertEqual(app.page, "calibration_detail")
            with patch("recorder.app.usb_mounts", return_value=[drive]), patch(
                    "recorder.app.mount_external_drives", return_value=[]):
                app.input("press")
            process = Mock()
            process.is_alive.return_value = False
            pipe = Mock()
            pipe.recv.return_value = (True, str(root / "calibrations" / source.path.name))
            app.copy_job = (process, pipe, None)
            app.open("copy")
            app.poll()
            self.assertEqual(app.page, "calibration_detail")
            self.assertEqual(app.status(), "Export complete")

    def test_export_preserves_calibration_dataset_and_uses_a_dated_folder(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = CalibrationFolder.create(root / "local", (9, 6), (640, 400), (0, 1))
            corners = chessboard_corners()
            sample = self.sample((Board(corners), Board(corners - (20, 0))))
            folder.store_pair(sample, (corners, corners - (20, 0)))
            folder.store_square(2.54)
            folder.save_result({"format": "stereo_intrinsics_v1", "checkerboard": {"square_size_cm": 2.54},
                                "stereo": {"baseline_m": BASELINE_M}})
            (folder.pairs / ".pair-partial").mkdir()
            (folder.path / "notes.txt").write_text("local notes")
            usb = root / "usb"
            usb.mkdir()
            mount = UsbMount(usb, "/dev/test", usb.stat().st_dev, "ext4")
            source, = calibration_entries(root / "local", root / "recordings")
            progress = []
            with patch("recorder.export.usb_mounts", return_value=[mount]):
                exported = Path(export_calibration(source, mount, lambda *counts: progress.append(counts)))
                with self.assertRaises(FileExistsError):
                    export_calibration(source, mount)
            self.assertEqual(exported, usb / "calibrations" / folder.path.name)
            files = {Path(name) for name in ("session.json", "intrinsics.json", "pairs/000001/left.png",
                                             "pairs/000001/right.png", "pairs/000001/pair.json")}
            self.assertEqual({p.relative_to(exported) for p in exported.rglob("*") if p.is_file()}, files)
            for filename in files:
                self.assertEqual((exported / filename).read_bytes(), (folder.path / filename).read_bytes())
            total = sum((exported / name).stat().st_size for name in files)
            self.assertEqual(progress[0], (0, total))
            self.assertEqual(progress[-1], (total, total))
            self.assertEqual(list(exported.parent.iterdir()), [exported])

    def test_both_live_layouts_and_tile_entry(self):
        with TemporaryDirectory() as directory:
            wizard = CameraCalibration(CONTEXT, Path(directory))
            wizard.stage = Stage.COLLECT
            wizard.stop_deadline = None
            wizard.count, wizard.coverage = 8, (54, 62)
            wizard.message, wizard.shutter, wizard.dragging = "", 2100, False
            wizard.automatic = False
            wizard.frame_id, wizard.pending_capture, wizard.selected = 1, False, 0
            wizard.frames = (Image.new("RGB", (320, 200), "red"), Image.new("RGB", (320, 200), "blue"))
            for layout, point in ((CameraLayout.HORIZONTAL, (240, 85)), (CameraLayout.VERTICAL, (95, 180))):
                panel = Image.new("RGB", (320, 240))
                wizard.draw(Screen(panel), layout)
                self.assertEqual(panel.getpixel(point), (0, 0, 255))
                self.assertEqual(wizard.shown_id, 1)

            wizard.stage = Stage.TILE_SIZE
            wizard.digits, wizard.digit_index = [0, 0, 0, 0], 0
            wizard.send = Mock()
            wizard.input_size("press")
            wizard.send.assert_not_called()
            wizard.input_size("right")
            wizard.input_size("up")
            wizard.input_size("right")
            wizard.input_size("down")
            wizard.input_size("right")
            wizard.input_size("up")
            wizard.input_size("press")
            wizard.send.assert_called_once_with("Solve", 1.91)
            self.assertEqual(wizard.message, "Saving tile size...")

    @unittest.skipUnless(cv2 is not None, "requires OpenCV Python bindings")
    def test_discovers_and_locks_a_rendered_checkerboard(self):
        image = np.full((400, 640), 230, np.uint8)
        for row in range(7):
            for col in range(10):
                if (row + col) % 2 == 0:
                    y, x = 70 + 35 * row, 150 + 35 * col
                    image[y:y + 35, x:x + 35] = 20
        detector = BoardDetector(cv2)
        for images in ((image, np.roll(image, -22, axis=1)),
                       (np.rot90(image).copy(), np.rot90(image).copy())):
            boards = detector.pair(images)
            self.assertEqual([board.size for board in boards], [(9, 6), (9, 6)])
            locked = detector.pair(images, (9, 6))
            self.assertEqual([board.size for board in locked], [(9, 6), (9, 6)])
            self.assertTrue(sharp_board(cv2, images[0], locked[0]))
            blurred = cv2.GaussianBlur(images[0], (31, 31), 7)
            self.assertFalse(sharp_board(cv2, blurred, locked[0]))

    @unittest.skipUnless(cv2 is not None, "requires OpenCV Python bindings")
    def test_recovers_intrinsics_and_rectifies_projected_stereo_points(self):
        cols, rows = 9, 6
        observations = Observations((cols, rows), (640, 400))
        tile = 0.03
        target = np.zeros((cols * rows, 3), np.float32)
        target[:, :2] = np.array([(col * tile, row * tile)
                                  for row in range(rows) for col in range(cols)])
        matrix = np.array([[480, 0, 320], [0, 479, 200], [0, 0, 1]], dtype=float)
        distortion = np.array([-0.09, 0.03, 0.001, -0.002, 0.0])
        random = np.random.default_rng(11)
        for index in range(78):
            rvec = random.uniform(-0.35, 0.35, 3)
            offset = random.uniform((-0.20, -0.15, 0.50), (0.01, 0.02, 0.90))
            boards = []
            for shift in (0, BASELINE_M):
                points, _ = cv2.projectPoints(target, rvec, offset - (shift, 0, 0), matrix, distortion)
                boards.append(Board(points.reshape(rows, cols, 2)))
            left, right = (board.corners for board in boards)
            if index in (0, 51, 70):
                right = right.copy()
                right[::2, ::2] += (13, -15)
            observations.append((left, right))
        result, maps = solve(cv2, observations, tile * 100, (0, 1))
        self.assertEqual(len(maps), 2)
        self.assertEqual(result["accepted_pairs"], 78)
        self.assertLessEqual(result["fitted_pairs"], FIT_PAIR_LIMIT)
        self.assertNotIn(1, result["fitted_pair_indices"])
        self.assertLess(result["stereo"]["reprojection_rms_px"], 0.01)
        self.assertAlmostEqual(result["stereo"]["fitted_baseline_m"], BASELINE_M, places=3)
        np.testing.assert_allclose(result["left"]["camera_matrix"], matrix, atol=0.5)
        rectified = []
        for side, points in zip(("left", "right"), observations.pairs[1]):
            camera = result[side]
            rectified.append(cv2.undistortPoints(
                points.reshape(-1, 1, 2), np.array(camera["camera_matrix"]),
                np.array(camera["distortion_coefficients"]), R=np.array(camera["rectification_matrix"]),
                P=np.array(camera["projection_matrix"])))
        np.testing.assert_allclose(rectified[0][:, 0, 1], rectified[1][:, 0, 1], atol=0.03)
        loaded = rectification_maps(cv2, json.loads(json.dumps(result)), (640, 400), (0, 1))
        np.testing.assert_array_equal(maps[0][0], loaded[0][0])
        with self.assertRaisesRegex(ValueError, "camera order"):
            rectification_maps(cv2, result, (640, 400), (1, 0))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            worker = self.worker(root)
            folder = CalibrationFolder.create(root, (cols, rows), (640, 400), (0, 1))
            pair = observations.pairs[1]
            folder.store_pair(self.sample(tuple(Board(grid) for grid in pair)), pair)
            folder.store_square(tile * 100)
            old_result = {**result, "stereo": {**result["stereo"], "baseline_m": LEGACY_BASELINE_M}}
            folder.save_result(old_result)
            source, = calibration_entries(root, root / "recordings")
            reopened = CalibrationCapture(cv2, worker.stereo, None, Mock(), None, None, root, source)
            reopened.open_source()
            self.assertEqual(reopened.stage, Stage.RECTIFIED)
            self.assertTrue(reopened.saved)
            np.testing.assert_array_equal(reopened.maps[1][0], maps[1][0])
            refreshed = reopened.result
            self.assertEqual(refreshed["stereo"]["baseline_m"], BASELINE_M)
            self.assertAlmostEqual(np.linalg.norm(refreshed["stereo"]["translation_left_to_right_m"]), BASELINE_M)
            self.assertAlmostEqual(refreshed["stereo"]["disparity_to_depth_matrix"][3][2], 1 / BASELINE_M)
            reopened.folder.save_result(refreshed)
            self.assertEqual(CalibrationFolder(folder.path).metadata["baseline_m"], BASELINE_M)


if __name__ == "__main__":
    unittest.main()
