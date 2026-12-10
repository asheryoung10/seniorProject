"""Joystick controls for the camera calibration wizard."""
import time

from PIL import Image

from .calibration_worker import LIVE_STAGES, PREVIEW_BYTES, Stage, calibration_worker
from .camera_layout import CameraLayout
from .config import PREVIEW_STREAM_SIZE
from .exposure import EXPOSURE_STEP_US, MAX_EXPOSURE_US, MIN_EXPOSURE_US


class CameraCalibration:
    def __init__(self, context, root):
        self.context = context
        self.root = root
        self.process = None

    @property
    def active(self):
        return self.process is not None

    def start(self, config, source=None):
        self.config = config
        self.source = source
        self.stage = Stage.STARTING
        self.message = ""
        self.board_size = None
        self.detected_sizes = ((0, 0), (0, 0))
        self.count = 0
        self.coverage = (0, 0)
        self.result = None
        self.saved = False
        self.automatic = False
        self.can_collect = True
        self.selected = 0
        self.frame_id = self.shown_id = 0
        self.frames = self.shown_frames = (None, None)
        self.shutter = config.exposure_us
        self.dragging = False
        self.pending_capture = False
        self.digits = [0, 0, 0, 0]
        self.digit_index = 0
        self.stop_deadline = None
        self.stop_event = self.context.Event()
        self.pixels = self.context.Array("B", PREVIEW_BYTES * 2)
        self.metadata = self.context.RawArray("i", 7)
        self.connection, child = self.context.Pipe()
        process = self.context.Process(target=calibration_worker, name="camera-calibration", args=(
            config, self.stop_event, child, self.pixels, self.metadata, self.root, source))
        try:
            process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()
        self.process = process

    def stop(self):
        if self.active and self.stop_deadline is None:
            self.stop_event.set()
            self.stop_deadline = time.monotonic() + 15

    def send(self, action, value=None):
        if self.active and self.stop_deadline is None:
            try:
                self.connection.send((action, value))
            except (OSError, EOFError):
                self.message = "Camera calibration worker stopped"

    def actions(self):
        if self.stage == Stage.FIND_BOARD:
            return ("Capture", "Layout", "Light", "Back")
        if self.stage == Stage.CONFIRM:
            return ("Confirm", "Retry", "Layout", "Back")
        if self.stage == Stage.COLLECT:
            return ("Add", "Done", "Auto", "Heat", "Light", "Layout", "Back")
        if self.stage == Stage.RECTIFIED:
            return (*(() if self.saved else ("Save",)), *(("More",) if self.can_collect else ()),
                    "Light", "Layout", "Back")
        return ("Retry", "Back") if self.stage == Stage.FAILED else ("Cancel",)

    def input(self, action, layout, toggle_layout):
        if self.stop_deadline is not None or self.pending_capture:
            return False
        if self.stage == Stage.TILE_SIZE:
            self.input_size(action)
            return False
        options = self.actions()
        if self.dragging:
            if action == "press":
                self.dragging = False
            elif action in layout.navigation:
                step = EXPOSURE_STEP_US if action in ("up", "right") else -EXPOSURE_STEP_US
                shutter = min(MAX_EXPOSURE_US, max(MIN_EXPOSURE_US, self.shutter + step))
                if shutter != self.shutter:
                    self.shutter = shutter
                    self.send("Light", shutter)
            return False
        if self.stage == Stage.FAILED:
            if action in ("up", "down"):
                self.selected = int(action == "down")
        else:
            self.selected = layout.move(self.selected, action, len(options))
        if action != "press":
            return False

        label = options[self.selected]
        if label in ("Back", "Cancel"):
            if not self.active:
                return True
            self.stop()
        elif label == "Retry" and self.stage == Stage.FAILED:
            if not self.active:
                self.start(self.config, self.source)
        elif label == "Layout":
            toggle_layout()
        elif label == "Light":
            self.dragging = True
        elif label in ("Capture", "Add"):
            if self.shown_id:
                if label == "Capture":
                    self.pending_capture = True
                    self.frames = self.shown_frames
                self.send(label, self.shown_id)
            else:
                self.message = "Waiting for a synchronized stereo pair"
        else:
            self.send(label)
        return False

    def input_size(self, action):
        if action in ("left", "right"):
            step = -1 if action == "left" else 1
            self.digit_index = max(0, min(6, self.digit_index + step))
        elif action in ("up", "down") and self.digit_index < 4:
            step = 1 if action == "up" else -1
            self.digits[self.digit_index] = (self.digits[self.digit_index] + step) % 10
        elif action == "press":
            if self.digit_index == 6:
                self.stop()
            elif self.digit_index == 5:
                self.send("More")
            elif any(self.digits):
                a, b, c, d = self.digits
                self.send("Solve", (1000 * a + 100 * b + 10 * c + d) / 100)
                self.message = "Saving tile size..."
            else:
                self.message = "Enter the edge length of one square"

    def poll(self):
        if not self.active:
            return False
        if self.stop_deadline is not None and time.monotonic() >= self.stop_deadline and self.process.is_alive():
            self.process.kill()
        alive = self.process.is_alive()
        try:
            while self.connection.poll():
                status = self.connection.recv()
                self.pending_capture = False
                if status.stage != self.stage:
                    self.selected = self.digit_index = 0
                    self.dragging = False
                    self.shown_id = 0
                    if status.stage in LIVE_STAGES:
                        self.frames = (None, None)
                    if status.stage == Stage.TILE_SIZE and status.square_cm is not None:
                        self.digits = [int(digit) for digit in f"{round(status.square_cm * 100):04d}"]
                self.stage, self.message, self.board_size = status.stage, status.message, status.size
                self.count, self.coverage = status.count, status.coverage
                self.result, self.saved = status.result, status.saved
                self.automatic, self.can_collect = status.automatic, status.can_collect
        except (EOFError, OSError):
            pass
        if self.stage in LIVE_STAGES and not self.pending_capture and self.pixels.get_lock().acquire(False):
            try:
                frame_id, stage, left_cols, left_rows, right_cols, right_rows, actual_shutter = self.metadata[:]
                if stage == self.stage and frame_id != self.frame_id:
                    raw = bytes(self.pixels.get_obj())
                    self.frames = tuple(Image.frombytes("RGB", PREVIEW_STREAM_SIZE, data)
                                        for data in (raw[:PREVIEW_BYTES], raw[PREVIEW_BYTES:]))
                    self.detected_sizes = ((left_cols, left_rows), (right_cols, right_rows))
                    self.frame_id = frame_id
                    if not self.dragging:
                        self.shutter = actual_shutter
            finally:
                self.pixels.get_lock().release()
        if alive:
            return False
        self.process.join()
        self.process.close()
        self.connection.close()
        self.process = None
        if self.stop_deadline is not None:
            return True
        if self.stage != Stage.FAILED:
            self.stage = Stage.FAILED
            self.message = "Camera calibration worker exited early"
        self.pending_capture = False
        self.selected = 0
        return False

    def draw(self, screen, layout):
        from .intrinsics import TARGET_PAIRS

        if self.stop_deadline is not None:
            screen.menu("Camera intrinsics", (), 0, "Releasing cameras...")
        elif self.stage == Stage.TILE_SIZE:
            screen.calibration_tile_size(self.digits, self.digit_index, self.message)
        elif self.stage in (Stage.STARTING, Stage.SOLVING, Stage.FAILED):
            status = {Stage.STARTING: "Starting synchronized cameras...",
                      Stage.SOLVING: f"Solving from {self.count} synchronized pairs..."}
            screen.menu("Camera intrinsics", self.actions(), self.selected, self.message or status.get(self.stage, ""))
        else:
            title = {Stage.FIND_BOARD: "1. Find board", Stage.CONFIRM: "Confirm board",
                     Stage.COLLECT: "2. Collect poses", Stage.RECTIFIED: "Rectified stereo"}[self.stage]
            if self.stage == Stage.FIND_BOARD:
                left, right = (f"{cols}c x {rows}r" if cols else "searching" for cols, rows in self.detected_sizes)
                details = (f"L {left}  |  R {right}", "Show the entire checkerboard in both views")
            elif self.stage == Stage.CONFIRM:
                cols, rows = self.board_size
                details = (f"{cols} columns x {rows} rows", "Count the inner corners, then confirm")
            elif self.stage == Stage.COLLECT:
                left, right = self.coverage
                coverage = (f"Cov. L{left}% R{right}%" if layout == CameraLayout.VERTICAL
                            else f"Coverage  L {left}%  R {right}%")
                capture_mode = "Auto on" if self.automatic else f"Aim for {TARGET_PAIRS}"
                details = (f"{self.count} saved  |  {capture_mode}", coverage, "Change tilt and position")
            else:
                stereo = self.result["stereo"]
                fitted = stereo["fitted_baseline_m"] * 100
                rig = stereo["baseline_m"] * 100
                used = self.result.get("fitted_pairs", self.result["accepted_pairs"])
                details = (f"RMS {stereo['reprojection_rms_px']:.2f} px", f"Fit {fitted:.2f} cm  |  Rig {rig:.2f} cm",
                           f"{used} pairs used")
                if abs(fitted - rig) > 1.5:
                    details += ("Check tile size or add poses",)
            light = self.shutter if self.stage in LIVE_STAGES else None
            screen.calibration_preview(title, self.frames, layout, self.actions(), self.selected, details,
                                       message=self.message, light=light, dragging=self.dragging,
                                       auto_enabled=self.stage == Stage.COLLECT and self.automatic)
            if self.stage in LIVE_STAGES and self.frames[0] is not None and not self.pending_capture:
                self.shown_id, self.shown_frames = self.frame_id, self.frames

    def close(self):
        self.stop()
        while self.active:
            self.poll()
            if self.active:
                time.sleep(0.02)
