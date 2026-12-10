"""Calibrated live stereo depth at the display resolution."""
import math
import time

from PIL import Image

from .camera_layout import CameraLayout
from .config import PREVIEW_STREAM_SIZE
from .live_preview import LivePreview
from .stereo import Stereo
from .timing import RateWindow

NEAR_M, FAR_M = 0.35, 5.0
DEPTH_COLORS = ((255, 97, 57), (255, 198, 69), (76, 212, 150), (50, 150, 235), (55, 48, 155))
FRAME_SIZE = PREVIEW_STREAM_SIZE
PLANE_BYTES = math.prod(FRAME_SIZE)
DEPTH_FPS = 10


class DepthEstimator:
    """SGBM disparity followed by calibrated Z and invalid-match masking."""

    def __init__(self, rectifier):
        import numpy as np

        self.cv = cv = rectifier.cv
        self.geometry = rectifier.geometry
        self.left_valid, self.right_valid = rectifier.valid_masks()
        height, self.width = self.left_valid.shape
        self.columns = np.arange(self.width)[None, :]
        self.min_disparity = math.floor(self.geometry.disparity_offset)
        count = math.ceil((self.geometry.depth_factor / NEAR_M +
                           self.geometry.disparity_offset - self.min_disparity + 1) / 16) * 16
        self.left_pad = max(0, self.min_disparity + count)
        self.right_pad = max(0, -self.min_disparity)
        block = 5
        self.matcher = cv.StereoSGBM_create(
            minDisparity=self.min_disparity, numDisparities=count, blockSize=block,
            P1=8 * block**2, P2=32 * block**2, disp12MaxDiff=1, uniquenessRatio=12,
            speckleWindowSize=75, speckleRange=2, mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)
        self.center_y = height // 2
        values = np.arange(256)
        self.palette = np.column_stack([np.interp(values, np.linspace(0, 255, len(DEPTH_COLORS)), channel)
                                        for channel in np.array(DEPTH_COLORS).T]).astype(np.uint8)

    def measure(self, left, right):
        import numpy as np

        # Supply the search window at the borders, then reject any match whose
        # right coordinate falls in the padding or an invalid rectification area.
        padded = [self.cv.copyMakeBorder(plane, 0, 0, self.left_pad, self.right_pad, self.cv.BORDER_REPLICATE)
                  for plane in (left, right)]
        disparity = self.matcher.compute(*padded)[:, self.left_pad:self.left_pad + self.width].astype(np.float32) / 16
        corrected = disparity - self.geometry.disparity_offset
        x_right = np.rint(self.columns - disparity).astype(np.intp)
        inside = (x_right >= 0) & (x_right < self.width)
        right_valid = np.take_along_axis(self.right_valid, np.clip(x_right, 0, self.width - 1), axis=1)
        valid = ((disparity > self.min_disparity - 1) & (corrected > 0)
                 & self.left_valid & inside & right_valid)
        depth = np.full(disparity.shape, np.nan, np.float32)
        np.divide(self.geometry.depth_factor, corrected, out=depth, where=valid)
        depth[(depth < NEAR_M) | (depth > FAR_M)] = np.nan
        return depth

    def render(self, depth):
        import numpy as np

        valid = np.isfinite(depth)
        levels = np.zeros(depth.shape, dtype=np.uint8)
        levels[valid] = ((depth[valid] - NEAR_M) * (255 / (FAR_M - NEAR_M))).astype(np.uint8)
        rgb = self.palette[levels]
        rgb[~valid] = (16, 25, 34)
        y, x = self.center_y, self.width // 2
        center = depth[y-5:y+6, x-5:x+6]
        samples = center[np.isfinite(center)]
        center_mm = round(float(np.median(samples)) * 1000) if len(samples) >= 10 else -1
        return rgb, center_mm, round(float(valid.mean()) * 100)


def depth_capture(config, fitted, stop, pixels, state):
    from .stereo_geometry import calibrated_stereo

    with Stereo(config, native_luma=True) as stereo:
        rectifier = calibrated_stereo(fitted, stereo, FRAME_SIZE)
        depth_map = DepthEstimator(rectifier)
        if not stereo.start(stop):
            return
        generation = 0
        rate = RateWindow(time.monotonic())
        while not stop.is_set():
            start = time.monotonic()
            pair = stereo.read(stop, luma=True)
            if pair is None:
                return
            left, right = rectifier.rectify(pair.luma)
            colors, center_mm, coverage = depth_map.render(depth_map.measure(left, right))
            generation += 1
            rate.sample(time.monotonic(), generation)
            with pixels.get_lock():
                shared = memoryview(pixels.get_obj()).cast("B")
                shared[:PLANE_BYTES] = left.tobytes()
                shared[PLANE_BYTES:] = colors.tobytes()
                state[:] = (center_mm, coverage, round((rate.value or 0) * 10), generation)
            stop.wait(max(0, 1 / min(DEPTH_FPS, config.fps) - (time.monotonic() - start)))


class DepthMode(LivePreview):
    def __init__(self, context, get_fits):
        super().__init__(context, "Depth mode")
        self.get_fits = get_fits
        self.metrics = (-1, 0, 0)

    def choices(self):
        if not self.active:
            return ("Start", "Back")
        if self.stop_deadline is not None:
            return ()
        return ("Stop", "Layout") if self.frame is not None else ("Cancel",)

    def input(self, action, get_config, can_start, layout, toggle_layout):
        options = self.choices()
        if not options:
            return False
        navigation = layout if self.active and self.frame is not None else CameraLayout.VERTICAL
        self.selected = navigation.move(self.selected, action, len(options))
        if action != "press":
            return False
        label = options[self.selected]
        if label == "Back":
            return True
        if label == "Layout":
            toggle_layout()
        elif label != "Start":
            self.stop()
        elif not can_start:
            self.message = "Waiting for capture to stop"
        else:
            fits = self.get_fits()
            if fits:
                self.launch(depth_capture, (get_config(), fits), 4 * PLANE_BYTES, (-1, 0, 0))
            else:
                self.message = "Save a fit in Camera intrinsics first"
        return False

    def poll(self):
        state = self.latest()
        if state is not None:
            self.metrics = state
        self.finish_if_exited()

    def draw(self, screen, layout):
        if self.active and self.frame is not None and self.stop_deadline is None:
            frames = (Image.frombytes("L", FRAME_SIZE, self.frame[:PLANE_BYTES]),
                      Image.frombytes("RGB", FRAME_SIZE, self.frame[PLANE_BYTES:]))
            screen.depth_preview(frames, self.metrics, (NEAR_M, FAR_M), DEPTH_COLORS,
                                 self.choices(), self.selected, layout)
        else:
            message = self.message
            if self.active:
                message = "Releasing cameras..." if self.stop_deadline is not None else "Starting calibrated stereo..."
            screen.menu("Depth mode", self.choices(), self.selected, message or "Uses the latest compatible calibration")
