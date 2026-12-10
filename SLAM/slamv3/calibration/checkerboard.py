"""Checkerboard detection, made inspectable frame by frame.

OpenCV looks for the board's inner corners with findChessboardCornersSB on a contrast-normalised, *inverted* image
(the board's black outer squares otherwise merge with a dark monitor bezel and the grid is found shifted by one square).
A detection only counts as clean when its corners, undistorted with the current lens model, lie on a flat regular grid
(RMS distance from the best homography < `max_grid_error_px`); a board that is cut off or partly hidden fails that.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import numpy as np

SB_FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 5                 # squares across
    squares_y: int = 5                 # squares down
    square_m: float = 0.212            # edge of one square
    top_left: str = 'black'            # recorded for the report; detection does not need it
    max_grid_error_px: float = 0.5

    @property
    def inner(self) -> tuple[int, int]:
        """Inner corners (columns, rows), the pattern size OpenCV expects."""
        return self.squares_x - 1, self.squares_y - 1

    def object_points(self) -> np.ndarray:
        cols, rows = self.inner
        obj = np.zeros((cols * rows, 3), np.float32)
        obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * self.square_m
        return obj


@dataclass
class BoardDetection:
    found: bool
    corners: np.ndarray | None = None  # (N, 2) raw-image pixels, OpenCV order
    grid_error_px: float | None = None

    def clean(self, spec: BoardSpec) -> bool:
        return self.found and self.grid_error_px is not None and self.grid_error_px < spec.max_grid_error_px

    def status(self, spec: BoardSpec) -> str:
        if not self.found:
            return 'not found'
        return 'clean' if self.clean(spec) else f'distorted grid ({self.grid_error_px:.2f} px)'


@dataclass
class PairDetection:
    index: int
    left: BoardDetection
    right: BoardDetection

    def usable(self, spec: BoardSpec) -> bool:
        return self.left.clean(spec) and self.right.clean(spec)

    def label(self, spec: BoardSpec) -> str:
        if self.usable(spec):
            return 'both clean'
        l, r = self.left.clean(spec), self.right.clean(spec)
        if l or r:
            return 'left only' if l else 'right only'
        if self.left.found or self.right.found:
            return 'found, not clean'
        return 'no board'


def detector_input(image: np.ndarray) -> np.ndarray:
    """The image OpenCV actually searches: contrast-stretched and inverted."""
    return 255 - cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)


def detect(image: np.ndarray, spec: BoardSpec, K: np.ndarray | None = None, D: np.ndarray | None = None) -> BoardDetection:
    ok, corners = cv2.findChessboardCornersSB(detector_input(image), spec.inner, flags=SB_FLAGS)
    if not ok:
        return BoardDetection(False)
    corners = corners.reshape(-1, 2).astype(np.float64)
    pts = corners if K is None else cv2.undistortPoints(corners.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    grid = np.float64(np.mgrid[0:spec.inner[0], 0:spec.inner[1]].T.reshape(-1, 2))
    H, _ = cv2.findHomography(grid, pts, 0)
    if H is None:
        return BoardDetection(True, corners, float('inf'))
    fitted = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), H).reshape(-1, 2)
    return BoardDetection(True, corners, float(np.sqrt(np.mean(np.sum((fitted - pts) ** 2, 1)))))


def detect_pair(index: int, left: np.ndarray, right: np.ndarray, spec: BoardSpec, calibration=None) -> PairDetection:
    kl = (calibration.K_left, calibration.D_left) if calibration is not None else (None, None)
    kr = (calibration.K_right, calibration.D_right) if calibration is not None else (None, None)
    dl, dr = detect(left, spec, *kl), detect(right, spec, *kr)
    if dl.found and dr.found and np.dot(dl.corners[-1] - dl.corners[0], dr.corners[-1] - dr.corners[0]) < 0:
        dr.corners = dr.corners[::-1].copy()     # a square board can be found from either end; match the left order
    return PairDetection(index, dl, dr)


def detect_frames(recording, frames: Sequence[int], spec: BoardSpec, calibration=None,
                  progress: Callable[[float, str], None] | None = None, cancel: Callable[[], bool] | None = None) -> list[PairDetection]:
    """Detect the board in the given recording frames (raw images), in parallel. OpenCV releases the GIL."""
    from ..data import Cancelled
    progress = progress or (lambda f, t: None)
    cancel = cancel or (lambda: False)
    out: list[PairDetection] = []
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(detect_pair, i, *recording.pair(i), spec, calibration) for i in frames]
        for n, job in enumerate(jobs, 1):
            if cancel():
                for j in jobs:
                    j.cancel()
                raise Cancelled()
            out.append(job.result())
            if n % 10 == 0 or n == len(jobs):
                progress(n / len(jobs), f'board search {n}/{len(jobs)}')
    return out


def draw(image: np.ndarray, detection: BoardDetection, spec: BoardSpec, show_detector_input: bool = False) -> np.ndarray:
    """What OpenCV saw: the corners it found (coloured rows, first corner circled) and the grid check."""
    base = detector_input(image) if show_detector_input else image
    out = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if detection.found:
        cv2.drawChessboardCorners(out, spec.inner, detection.corners.reshape(-1, 1, 2).astype(np.float32), True)
        x, y = detection.corners[0]
        cv2.circle(out, (int(x), int(y)), 9, (255, 255, 255), 2)
    colour = (90, 220, 120) if detection.clean(spec) else (60, 170, 255) if detection.found else (90, 90, 255)
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (25, 25, 25), -1)
    cv2.putText(out, detection.status(spec), (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, colour, 1, cv2.LINE_AA)
    return out


def board_pose(corners: np.ndarray, spec: BoardSpec, K: np.ndarray, D: np.ndarray) -> tuple[float, float]:
    """(distance m, tilt deg) of the board from one camera."""
    ok, rvec, tvec = cv2.solvePnP(spec.object_points(), corners.astype(np.float32), K, D)
    tilt = float(np.degrees(np.arccos(abs(cv2.Rodrigues(rvec)[0][2, 2]))))
    return float(np.linalg.norm(tvec)), tilt


def coverage(detections: Sequence[PairDetection], spec: BoardSpec, calibration=None) -> dict:
    """How varied the selected views are: what a lens calibration needs (distances, tilts, image coverage)."""
    views = [d for d in detections if d.usable(spec)]
    if not views:
        return dict(views=0, distance_m=None, distance_ratio=0.0, max_tilt_deg=0.0, image_coverage=0.0)
    corners = np.vstack([d.left.corners for d in views])
    w, h = (calibration.image_size if calibration is not None else (640, 400))
    cells = np.zeros((4, 6), bool)
    gx = np.clip((corners[:, 0] / w * 6).astype(int), 0, 5)
    gy = np.clip((corners[:, 1] / h * 4).astype(int), 0, 3)
    cells[gy, gx] = True
    out = dict(views=len(views), image_coverage=float(cells.mean()))
    if calibration is not None:
        poses = [board_pose(d.left.corners, spec, calibration.K_left, calibration.D_left) for d in views]
        z = np.array([p[0] for p in poses])
        out.update(distance_m=[float(z.min()), float(np.median(z)), float(z.max())], distance_ratio=float(z.max() / z.min()),
                   max_tilt_deg=float(max(p[1] for p in poses)))
    else:
        out.update(distance_m=None, distance_ratio=0.0, max_tilt_deg=0.0)
    return out


def corner_heatmap(detections: Sequence[PairDetection], spec: BoardSpec, size: tuple[int, int], side: str = 'left') -> np.ndarray:
    """Where in the image the selected views put board corners (uint8, brighter = more)."""
    w, h = size
    acc = np.zeros((h // 8, w // 8), np.float32)
    for d in detections:
        det = d.left if side == 'left' else d.right
        if d.usable(spec):
            c = (det.corners / 8).astype(int)
            np.add.at(acc, (np.clip(c[:, 1], 0, acc.shape[0] - 1), np.clip(c[:, 0], 0, acc.shape[1] - 1)), 1)
    acc = cv2.GaussianBlur(acc, (0, 0), 2)
    return cv2.resize((255 * acc / max(acc.max(), 1e-6)).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
