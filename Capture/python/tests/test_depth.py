from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from recorder.app import DEPTH_LABEL, RecorderApp
from recorder.camera_layout import CameraLayout
from recorder.depth import DEPTH_COLORS, DepthEstimator, FAR_M, FRAME_SIZE, NEAR_M
from recorder.display import Screen
from recorder.stereo_geometry import CalibratedStereo, PinholeStereo

try:
    import cv2
except ImportError:
    cv2 = None


class DepthTests(unittest.TestCase):
    def test_extras_can_open_depth_setup_without_a_fit(self):
        with TemporaryDirectory() as directory:
            config = SimpleNamespace(exposure_us=2000, camera_indices=(0, 1))
            app = RecorderApp({"stereo": config}, Path(directory) / "recordings")
            app.select_menu("Extras")
            app.selected = app.choices().index(DEPTH_LABEL)
            app.input("press")
            self.assertEqual(app.page, "depth")
            app.input("press")
            self.assertIn("Camera intrinsics", app.depth.message)
            app.input("down")
            app.input("press")
            self.assertEqual(app.page, "extras")

    def test_start_and_layout_use_depth_controller(self):
        app = RecorderApp({"stereo": SimpleNamespace(exposure_us=2000)}, Path("/tmp/unused-recordings"))
        depth = app.depth
        depth.get_fits = lambda: ("calibration",)
        depth.launch = Mock()
        config = Mock()
        depth.input("press", config, True, CameraLayout.HORIZONTAL, Mock())
        self.assertEqual(depth.launch.call_args.args[1], (config.return_value, ("calibration",)))
        depth.process, depth.frame = Mock(), b"frame"
        toggle = Mock()
        depth.input("right", config, True, CameraLayout.HORIZONTAL, toggle)
        depth.input("press", config, True, CameraLayout.HORIZONTAL, toggle)
        toggle.assert_called_once()

    def test_preview_has_two_clear_image_panes_in_both_layouts(self):
        left = Image.new("L", FRAME_SIZE, 97)
        depth = Image.new("RGB", FRAME_SIZE, "blue")
        for layout, point in ((CameraLayout.HORIZONTAL, (240, 84)), (CameraLayout.VERTICAL, (95, 180))):
            panel = Image.new("RGB", (320, 240))
            Screen(panel).depth_preview((left, depth), (1200, 75, 92), (NEAR_M, FAR_M), DEPTH_COLORS,
                                        ("Stop", "Layout"), 0, layout)
            self.assertEqual(panel.getpixel(point), (0, 0, 255))

    @unittest.skipUnless(cv2 is not None, "requires OpenCV")
    def test_depth_from_known_disparity_and_invalid_left_edge(self):
        width, height = FRAME_SIZE
        geometry = PinholeStereo((270, 270), (159.5, 99.5), 0, 27)
        visible = np.ones((height, width), dtype=bool)
        rectifier = SimpleNamespace(cv=cv2, geometry=geometry, valid_masks=lambda: (visible, visible))
        estimator = DepthEstimator(rectifier)
        shift = 24
        rng = np.random.default_rng(721)
        left = cv2.GaussianBlur(rng.integers(0, 255, (height, width), dtype=np.uint8), (3, 3), 0)
        right = np.pad(left[:, shift:], ((0, 0), (0, shift)))
        measured = estimator.measure(left, right)
        self.assertTrue(np.isnan(measured[:, :shift - 1]).all())
        image, center_mm, coverage = estimator.render(measured)
        self.assertEqual(image.shape, (height, width, 3))
        self.assertAlmostEqual(center_mm / 1000, 27 / shift, delta=0.02)
        self.assertGreater(coverage, 75)

    @unittest.skipUnless(cv2 is not None, "requires OpenCV")
    def test_full_resolution_fit_scales_at_pixel_centers(self):
        k = [[540, 0, 300], [0, 540, 200], [0, 0, 1]]
        camera = {"camera_matrix": k, "distortion_coefficients": [0] * 5,
                  "rectification_matrix": np.eye(3).tolist()}
        result = {
            "format": "stereo_intrinsics_v1",
            "image_size": [640, 400],
            "stereo": {"baseline_m": 0.1016},
            "left": {**camera, "camera_index": 0, "projection_matrix": [row + [0] for row in k]},
            "right": {**camera, "camera_index": 1,
                      "projection_matrix": [k[0] + [-540 * 0.1016], k[1] + [0], k[2] + [0]]},
        }
        rectifier = CalibratedStereo(cv2, result, (640, 400), (0, 1), (320, 200))
        self.assertEqual(rectifier.geometry.principal, (149.75, 99.75))
        self.assertEqual(rectifier.geometry.focal, (270, 270))
        self.assertAlmostEqual(rectifier.geometry.depth_factor, 270 * 0.1016)
        self.assertEqual(rectifier.valid_masks()[0].shape, (200, 320))
