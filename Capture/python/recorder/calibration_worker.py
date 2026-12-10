"""Worker for checkerboard collection, calibration fitting, and rectified review."""
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
import logging
import signal
import time

from .calibration_files import CalibrationFolder, current_fit, read_json
from .config import PREVIEW_STREAM_SIZE
from .gpio import gpio_workdir
from .stereo import Stereo, StereoPair


class Stage(IntEnum):
    STARTING = 0
    FIND_BOARD = 1
    CONFIRM = 2
    COLLECT = 3
    TILE_SIZE = 4
    SOLVING = 5
    RECTIFIED = 6
    FAILED = 7


PREVIEW_BYTES = PREVIEW_STREAM_SIZE[0] * PREVIEW_STREAM_SIZE[1] * 3
LIVE_STAGES = (Stage.FIND_BOARD, Stage.COLLECT, Stage.RECTIFIED)


def annotated_preview(cv, plane, board=None, coverage=None):
    from .intrinsics import COVERAGE_COLS, COVERAGE_ROWS
    import numpy as np

    width, height = PREVIEW_STREAM_SIZE
    gray = cv.resize(plane, (width, height), interpolation=cv.INTER_AREA)
    image = cv.cvtColor(gray, cv.COLOR_GRAY2RGB)
    if coverage is not None:
        tint = image.copy()
        for row, col in np.argwhere(coverage < 3):
            x, y = col * width // COVERAGE_COLS, row * height // COVERAGE_ROWS
            right = (col + 1) * width // COVERAGE_COLS - 2
            bottom = (row + 1) * height // COVERAGE_ROWS - 2
            color = ((245, 119, 44), (206, 144, 76), (172, 150, 112))[coverage[row, col]]
            cv.rectangle(tint, (x + 1, y + 1), (right, bottom), color, -1)
        image = cv.addWeighted(image, 0.72, tint, 0.28, 0)
    if board is not None:
        scale = np.array((width / plane.shape[1], height / plane.shape[0]))
        points = np.rint(board.corners * scale).astype(np.int32)
        for row in points:
            cv.polylines(image, [row], False, (90, 218, 205), 1, cv.LINE_AA)
        for x, y in points.reshape(-1, 2):
            cv.circle(image, (x, y), 3, (18, 32, 41), -1, cv.LINE_AA)
            cv.circle(image, (x, y), 2, (120, 255, 215), -1, cv.LINE_AA)
    return image


@dataclass(frozen=True)
class Sample:
    frame: StereoPair
    boards: tuple
    exposure: tuple


@dataclass(frozen=True)
class Status:
    stage: Stage
    message: str = ""
    size: tuple | None = None
    count: int = 0
    coverage: tuple = (0, 0)
    result: dict | None = None
    square_cm: float | None = None
    automatic: bool = False
    can_collect: bool = True
    saved: bool = False


class CalibrationCapture:
    def __init__(self, cv, stereo, stop, connection, pixels, metadata, root, source=None):
        from .intrinsics import BoardDetector

        self.cv = cv
        self.stereo = stereo
        self.stop = stop
        self.connection = connection
        self.pixels = pixels
        self.metadata = metadata
        self.root = root
        self.source = source
        self.folder = None
        self.detector = BoardDetector(cv)
        self.recent = deque(maxlen=12)
        self.frame_id = 0
        self.stage = Stage.FIND_BOARD
        self.observations = None
        self.candidate = None
        self.heatmap = True
        self.automatic = False
        self.auto_due = 0.0
        self.maps = None
        self.result = None
        self.saved = False

    def report(self, message=""):
        coverage = self.observations.coverage_percent if self.observations else (0, 0)
        count = len(self.observations.pairs) if self.observations else 0
        size = self.observations.board_size if self.observations else (
            self.candidate.boards[0].size if self.candidate else None)
        self.connection.send(Status(
            stage=self.stage, message=message, size=size, count=count, coverage=coverage,
            result=self.result if self.stage == Stage.RECTIFIED else None,
            square_cm=self.folder.square_cm if self.folder else None, automatic=self.automatic,
            can_collect=self.source is None or not self.source.legacy, saved=self.saved))

    def open_source(self):
        from .intrinsics import MIN_PAIRS
        from .stereo_geometry import open_rectified_fit

        if self.source is None:
            return ""
        if self.source.legacy:
            self.result, self.maps = open_rectified_fit(self.cv, read_json(self.source.path),
                                                        self.stereo.luma_size, self.stereo.config.camera_indices)
            self.saved = True
            self.stage = Stage.RECTIFIED
            return "Saved calibration"
        self.folder = CalibrationFolder(self.source.path)
        self.observations = self.folder.load(self.stereo.config, self.stereo.luma_size)
        result = current_fit(self.folder.result, self.folder.square_cm)
        if result is not None:
            try:
                self.result, self.maps = open_rectified_fit(self.cv, result, self.stereo.luma_size,
                                                            self.stereo.config.camera_indices)
            except (ValueError, KeyError, TypeError, self.cv.error) as error:
                logging.warning("Could not load %s: %s", self.folder.result, error)
            else:
                self.saved = True
                self.stage = Stage.RECTIFIED
                return "Saved calibration"
        if len(self.observations.pairs) >= MIN_PAIRS:
            self.stage = Stage.TILE_SIZE
            return "Saved pairs loaded. Check tile size"
        self.stage = Stage.COLLECT
        return "Saved pairs loaded. Add more poses"

    def take_frame(self):
        pair = self.stereo.read(self.stop, luma=True)
        if pair is None:
            return
        self.frame_id += 1
        frames = pair.luma
        boards = (None, None)
        if self.stage == Stage.RECTIFIED:
            frames = tuple(self.cv.remap(image, *maps, self.cv.INTER_LINEAR)
                           for image, maps in zip(frames, self.maps))
        else:
            board_size = self.observations.board_size if self.stage == Stage.COLLECT else None
            boards = self.detector.pair(frames, board_size)
            sample = Sample(pair, boards, self.stereo.applied)
            self.recent.append((self.frame_id, sample))
            now = time.monotonic()
            if self.stage == Stage.COLLECT and self.automatic and now >= self.auto_due:
                self.auto_due = now + 0.75
                self.accept(sample, automatic=True)
        heat = self.observations.coverage if self.stage == Stage.COLLECT and self.heatmap else (None, None)
        preview = tuple(annotated_preview(self.cv, image, board, coverage)
                        for image, board, coverage in zip(frames, boards, heat))
        dimensions = tuple(n for board in boards for n in (board.size if board is not None else (0, 0)))
        with self.pixels.get_lock():
            raw = memoryview(self.pixels.get_obj()).cast("B")
            for side, image in enumerate(preview):
                raw[side * PREVIEW_BYTES:(side + 1) * PREVIEW_BYTES] = image.tobytes()
            self.metadata[:] = (self.frame_id, self.stage, *dimensions, self.stereo.applied[0])

    def store(self, sample, corners):
        try:
            self.folder.store_pair(sample, corners)
        except OSError as error:
            self.automatic = False
            logging.warning("Could not save calibration pair: %s", error)
            self.report(f"Pair save failed: {error.strerror or error}")
            return False
        return True

    def accept(self, sample, *, automatic=False):
        from .intrinsics import sharp_board

        corners, message = self.observations.check(sample.boards, automatic=automatic)
        if corners is None:
            if not automatic:
                self.report(message)
            return
        if automatic:
            try:
                sharp = all(sharp_board(self.cv, image, board)
                            for image, board in zip(sample.frame.luma, sample.boards))
            except self.cv.error:
                return
            if not sharp:
                return
        if self.store(sample, corners):
            self.observations.append(corners)
            self.report("Auto: pair saved" if automatic else "Pair saved")

    def save_result(self):
        try:
            self.folder.save_result(self.result)
        except OSError as error:
            logging.warning("Could not save calibration fit: %s", error)
            self.report(f"Fit save failed: {error.strerror or error}")
        else:
            self.saved = True
            self.report("Calibration saved")

    def command(self, action, value):
        from .intrinsics import MIN_PAIRS, Observations, paired_corners, solve

        if (action, self.stage) in (("Capture", Stage.FIND_BOARD), ("Add", Stage.COLLECT)):
            sample = next((sample for frame, sample in self.recent if frame == value), None)
            if sample is None:
                self.report("Wait for a fresh synchronized preview")
            elif action == "Capture":
                left = sample.boards[0]
                if left is None or paired_corners(sample.boards, left.size, self.stereo.luma_size) is None:
                    self.report("Both views need the full checkerboard")
                    return
                self.candidate = sample
                self.stage = Stage.CONFIRM
                self.report()
            else:
                self.accept(sample)
        elif action == "Confirm" and self.stage == Stage.CONFIRM:
            size = self.candidate.boards[0].size
            if self.folder is None:
                try:
                    self.folder = CalibrationFolder.create(self.root, size, self.stereo.luma_size,
                                                           self.stereo.config.camera_indices)
                except OSError as error:
                    self.report(f"Folder creation failed: {error.strerror or error}")
                    return
            corners = paired_corners(self.candidate.boards, size, self.stereo.luma_size)
            if self.store(self.candidate, corners):
                self.observations = Observations(size, self.stereo.luma_size)
                self.observations.append(corners)
                self.recent.clear()
                self.candidate = None
                self.stage = Stage.COLLECT
                self.report("First pair saved")
        elif action == "Retry" and self.stage == Stage.CONFIRM:
            self.candidate = self.folder = None
            self.recent.clear()
            self.stage = Stage.FIND_BOARD
            self.report()
        elif action == "Heat" and self.stage == Stage.COLLECT:
            self.heatmap = not self.heatmap
            self.report("Orange shows sparse areas" if self.heatmap else "Coverage overlay off")
        elif action == "Auto" and self.stage == Stage.COLLECT:
            self.automatic = not self.automatic
            self.report("Capturing sharp, distinct pairs" if self.automatic else "Manual capture")
        elif action == "Light" and self.stage in LIVE_STAGES:
            if value != self.stereo.requested_exposure:
                self.stereo.set_exposure(value, self.stop)
        elif action == "Done" and self.stage == Stage.COLLECT:
            if len(self.observations.pairs) >= MIN_PAIRS:
                self.automatic = False
                self.stage = Stage.TILE_SIZE
                self.recent.clear()
                self.report()
            else:
                self.report(f"Collect at least {MIN_PAIRS} different poses")
        elif action == "More" and self.stage in (Stage.TILE_SIZE, Stage.RECTIFIED) and self.folder is not None:
            self.stage = Stage.COLLECT
            self.maps = None
            self.report()
        elif action == "Save" and self.stage == Stage.RECTIFIED and self.folder is not None:
            self.save_result()
        elif action == "Solve" and self.stage == Stage.TILE_SIZE:
            try:
                self.folder.store_square(value)
            except OSError as error:
                self.report(f"Could not save tile size: {error.strerror or error}")
                return
            self.stage = Stage.SOLVING
            self.report()
            try:
                self.result, self.maps = solve(self.cv, self.observations, value, self.stereo.config.camera_indices)
            except (ValueError, self.cv.error) as error:
                logging.warning("Camera calibration fit failed in %s: %s", self.folder.path.name, error)
                self.stage = Stage.TILE_SIZE
                self.report("Fit failed. Pairs saved. Add tilted views")
            else:
                self.stage = Stage.RECTIFIED
                self.saved = False
                self.save_result()

    def run(self):
        self.report(self.open_source())
        while not self.stop.is_set():
            live = self.stage in LIVE_STAGES
            while self.connection.poll(0 if live else 0.08):
                self.command(*self.connection.recv())
                if self.stop.is_set():
                    return
                live = self.stage in LIVE_STAGES
            if live:
                start = time.monotonic()
                self.take_frame()
                self.stop.wait(max(0, 0.10 - (time.monotonic() - start)))


def calibration_worker(config, stop, connection, pixels, metadata, root, source):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with connection:
        try:
            import cv2
        except ImportError:
            connection.send(Status(Stage.FAILED, "Install python3-opencv to use calibration"))
            return
        cv2.setNumThreads(1)
        try:
            with gpio_workdir(), Stereo(config, native_luma=True) as stereo:
                if stereo.start(stop):
                    CalibrationCapture(cv2, stereo, stop, connection, pixels, metadata, root, source).run()
        except EOFError:
            return
        except Exception as error:
            logging.exception("Camera calibration failed")
            connection.send(Status(Stage.FAILED, str(error)))


