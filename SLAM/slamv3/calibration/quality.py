"""Rectification quality check on real stereo frames."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .model import Rectifier, StereoCalibration


def mutual_sift_matches(left: np.ndarray, right: np.ndarray, ratio: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest-neighbour SIFT matches with a ratio test (on CLAHE images)."""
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
