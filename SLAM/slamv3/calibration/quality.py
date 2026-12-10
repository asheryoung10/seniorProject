"""Checks of a calibration on real images: do rectified rows line up, and how big are the board squares in 3D."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .model import Rectifier, StereoCalibration


def mutual_sift_matches(left: np.ndarray, right: np.ndarray, ratio: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest-neighbour SIFT matches with a ratio test (on CLAHE images). Calibration-time matcher only."""
    clahe = cv2.createCLAHE(3.0, (8, 8))
    sift = cv2.SIFT_create(3000, contrastThreshold=0.01)
    ka, da = sift.detectAndCompute(clahe.apply(left), None)
    kb, db = sift.detectAndCompute(clahe.apply(right), None)
    if da is None or db is None:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher()
    back = {m[0].queryIdx: m[0].trainIdx for m in matcher.knnMatch(db, da, 1)}
    good = [m[0] for m in matcher.knnMatch(da, db, 2)
            if len(m) == 2 and m[0].distance < ratio * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx]
    return (np.float64([ka[m.queryIdx].pt for m in good]).reshape(-1, 2),
            np.float64([kb[m.trainIdx].pt for m in good]).reshape(-1, 2))


def row_check(calibration: StereoCalibration, recording, frames: Sequence[int] | None = None) -> dict:
    """Vertical mismatch v_left - v_right of SIFT matches between rectified images. Usable: median |dv| <= ~1 px."""
    rect = Rectifier(calibration)
    frames = list(frames) if frames is not None else list(range(0, len(recording), max(1, len(recording) // 30)))
    dv, du = [], []
    for i in frames:
        l, r = rect.pair(*recording.pair(i))
        a, b = mutual_sift_matches(l, r, 0.7)
        if len(a):
            d = a - b
            keep = np.abs(d[:, 1]) < 25
            dv.extend(d[keep, 1]); du.extend(d[keep, 0])
    dv, du = np.asarray(dv), np.asarray(du)
    if not len(dv):
        return dict(matches=0, median_abs_dv_px=float('nan'), within_1p5=0.0, ok=False)
    out = dict(matches=int(len(dv)), frames=len(frames), median_dv_px=float(np.median(dv)), median_abs_dv_px=float(np.median(np.abs(dv))),
               within_1p5=float(np.mean(np.abs(dv) < 1.5)), wrong_sign=float(np.mean(np.sign(du) == np.sign(calibration.focal_baseline))))
    out['ok'] = bool(out['median_abs_dv_px'] <= 1.2 and out['within_1p5'] >= 0.6)
    return out


def board_squares(calibration: StereoCalibration, views: Sequence, rows_cols: tuple[int, int], offset_px: float | None = None) -> np.ndarray:
    """Per view: (median 3D edge of a square in m, median depth in m), triangulated from the rectified corners with the
    right image shifted by `offset_px` (default: the calibration's own offset)."""
    c = calibration
    offset = c.right_shift_px if offset_px is None else offset_px
    f, cx, cy, tx = c.P_rect_left[0, 0], c.P_rect_left[0, 2], c.P_rect_left[1, 2], c.P_rect_right[0, 3]
    rows, cols = rows_cols
    out = []
    for left, right in views:
        rl = cv2.undistortPoints(left.reshape(-1, 1, 2), c.K_left, c.D_left, R=c.R_rect_left, P=c.P_rect_left).reshape(-1, 2)
        rr = cv2.undistortPoints(right.reshape(-1, 1, 2), c.K_right, c.D_right, R=c.R_rect_right, P=c.P_rect_right).reshape(-1, 2)
        with np.errstate(divide='ignore', invalid='ignore'):
            z = tx / (rr[:, 0] + offset - rl[:, 0])
        p = np.c_[(rl[:, 0] - cx) * z / f, (rl[:, 1] - cy) * z / f, z].reshape(rows, cols, 3)
        edges = np.r_[np.linalg.norm(np.diff(p, axis=0), axis=2).ravel(), np.linalg.norm(np.diff(p, axis=1), axis=2).ravel()]
        out.append((np.median(edges), np.median(z)))
    return np.array(out, float)


def solve_offset(calibration: StereoCalibration, views: Sequence, rows_cols: tuple[int, int], square_m: float) -> float:
    """Disparity offset (px) that makes the median board square measure `square_m` (bisection)."""
    lo, hi = -40.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        s = board_squares(calibration, views, rows_cols, mid)[:, 0]
        s = s[np.isfinite(s) & (s > 0)]
        size = np.median(s) if len(s) else np.inf
        lo, hi = (mid, hi) if size > square_m else (lo, mid)
    return (lo + hi) / 2
