"""Corner detection with tunable filters, KLT tracking, and sparse stereo triangulation of corners.

The same `FeatureDetector` is used by the feature-tuning screen and by visual odometry, so what you see while tuning is
exactly what the tracker gets.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import FeatureParams, TrackingParams

LK = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))


@dataclass
class Corners:
    """Detected corners of one image, with what each filter removed (for display)."""
    points: np.ndarray                          # (N, 2) float32, kept corners
    processed: np.ndarray                       # image the detector and tracker work on (CLAHE / blur applied)
    rejected_weak: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))      # below min_eigenvalue
    rejected_flat: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))      # below min_local_contrast

    def __len__(self):
        return len(self.points)


class FeatureDetector:
    def __init__(self, params: FeatureParams):
        self.p = params
        self.clahe = cv2.createCLAHE(clipLimit=params.clahe_clip, tileGridSize=(8, 8)) if params.clahe_clip > 0 else None

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        out = self.clahe.apply(image) if self.clahe is not None else image
        if self.p.blur_sigma > 0:
            out = cv2.GaussianBlur(out, (0, 0), self.p.blur_sigma)
        return out

    def _good_features(self, processed: np.ndarray, mask: np.ndarray | None, count: int) -> np.ndarray:
        found = cv2.goodFeaturesToTrack(processed, count, self.p.quality_level, self.p.min_distance,
                                        mask=mask, blockSize=self.p.block_size)
        return np.empty((0, 2), np.float32) if found is None else found.reshape(-1, 2)

    def detect(self, image: np.ndarray, valid_mask: np.ndarray | None = None) -> Corners:
        """Corners of a rectified image. `valid_mask`: pixels that came from the raw image (no black border)."""
        p = self.p
        processed = self.preprocess(image)
        mask = None
        if valid_mask is not None:
            mask = cv2.erode(valid_mask.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
        if p.grid_cols > 0 and p.grid_rows > 0:
            h, w = image.shape
            per_cell = max(1, p.max_corners // (p.grid_cols * p.grid_rows))
            chunks = []
            for gy in range(p.grid_rows):
                for gx in range(p.grid_cols):
                    cell = np.zeros_like(processed)
                    cell[gy * h // p.grid_rows:(gy + 1) * h // p.grid_rows, gx * w // p.grid_cols:(gx + 1) * w // p.grid_cols] = 255
                    if mask is not None:
                        cell &= mask
                    chunks.append(self._good_features(processed, cell, per_cell))
            points = np.vstack(chunks) if chunks else np.empty((0, 2), np.float32)
        else:
            points = self._good_features(processed, mask, p.max_corners)
        weak = flat = np.empty((0, 2), np.float32)
        if len(points) and p.min_eigenvalue > 0:
            eig = cv2.cornerMinEigenVal(processed, p.block_size, 3)
            strength = eig[points[:, 1].astype(int), points[:, 0].astype(int)]
            weak, points = points[strength < p.min_eigenvalue], points[strength >= p.min_eigenvalue]
        if len(points) and p.min_local_contrast > 0:
            std = local_std(image, p.contrast_window)
            contrast = std[points[:, 1].astype(int), points[:, 0].astype(int)]
            flat, points = points[contrast < p.min_local_contrast], points[contrast >= p.min_local_contrast]
        return Corners(points.astype(np.float32), processed, weak.astype(np.float32), flat.astype(np.float32))


def local_std(image: np.ndarray, window: int) -> np.ndarray:
    """Grey-level standard deviation in a window around every pixel."""
    f = image.astype(np.float32)
    k = (window, window)
    mean = cv2.blur(f, k)
    return np.sqrt(np.maximum(cv2.blur(f * f, k) - mean * mean, 0))


def track(source: np.ndarray, target: np.ndarray, points: np.ndarray, max_backtrack_px: float = .5) -> tuple[np.ndarray, np.ndarray]:
    """Forward-backward pyramidal Lucas-Kanade. Returns tracked positions (N, 2) and a validity mask."""
    if len(points) == 0:
        return np.empty((0, 2), np.float32), np.zeros(0, bool)
    start = np.asarray(points, np.float32).reshape(-1, 1, 2)
    forward, ok_f, _ = cv2.calcOpticalFlowPyrLK(source, target, start, None, **LK)
    backward, ok_b, _ = cv2.calcOpticalFlowPyrLK(target, source, forward, None, **LK)
    returned = np.linalg.norm((backward - start).reshape(-1, 2), axis=1)
    return forward.reshape(-1, 2), (ok_f.ravel() == 1) & (ok_b.ravel() == 1) & (returned < max_backtrack_px)


@dataclass
class StereoFrame:
    """One rectified frame prepared for tracking: processed left image, its corners, and 3D points for those corners
    that were found in the right image (camera coordinates of the rectified left camera)."""
    image: np.ndarray
    corners: np.ndarray                 # (N, 2)
    point_index: np.ndarray             # (M,) indices into corners
    points: np.ndarray                  # (M, 3)
    right_pixels: np.ndarray            # (M, 2) where those corners were found in the right image
    rejected_weak: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))
    rejected_flat: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))

    def point_map(self) -> dict[int, np.ndarray]:
        return {int(i): p for i, p in zip(self.point_index, self.points)}


class StereoFeatures:
    """Corners in the left image, tracked into the right image of the same rectified pair and triangulated.

    A corner gets a 3D point only if the reverse track returns within the backtrack limit, the rows agree within
    `stereo_max_row_diff_px`, the triangulated point is in the depth window and in front of both cameras, and it
    reprojects within `max_reprojection_px` in both images. Signed geometry throughout (no abs(disparity)).
    """

    def __init__(self, P_left: np.ndarray, P_right: np.ndarray, features: FeatureParams, tracking: TrackingParams,
                 valid_left: np.ndarray | None = None):
        self.pl, self.pr = np.asarray(P_left, float), np.asarray(P_right, float)
        self.f, self.t = features, tracking
        self.detector = FeatureDetector(features)
        self.valid_left = valid_left
        self.clahe = self.detector.clahe

    def prepare(self, left: np.ndarray, right: np.ndarray) -> StereoFrame:
        c = self.detector.detect(left, self.valid_left)
        right_processed = self.detector.preprocess(right)
        index, points, right_px = self.triangulate(c.processed, right_processed, c.points)
        return StereoFrame(c.processed, c.points, index, points, right_px, c.rejected_weak, c.rejected_flat)

    def triangulate(self, left: np.ndarray, right: np.ndarray, corners: np.ndarray):
        empty = np.empty(0, int), np.empty((0, 3)), np.empty((0, 2))
        tracked, valid = track(left, right, corners, self.f.track_backtrack_px)
        if not len(corners):
            return empty
        valid &= np.abs(corners[:, 1] - tracked[:, 1]) <= self.f.stereo_max_row_diff_px
        idx = np.flatnonzero(valid)
        if not len(idx):
            return empty
        h = cv2.triangulatePoints(self.pl, self.pr, corners[idx].T.astype(float), tracked[idx].T.astype(float)).T
        ok = np.abs(h[:, 3]) > 1e-9
        X = np.full((len(idx), 3), np.nan)
        X[ok] = h[ok, :3] / h[ok, 3:]
        with np.errstate(invalid='ignore'):
            ok &= np.isfinite(X).all(1) & (X[:, 2] >= self.t.min_depth_m) & (X[:, 2] <= self.t.max_depth_m)
        Xh = np.c_[np.nan_to_num(X), np.ones(len(X))]
        pl, pr = Xh @ self.pl.T, Xh @ self.pr.T
        ok &= (pl[:, 2] > 0) & (pr[:, 2] > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            el = np.linalg.norm(pl[:, :2] / pl[:, 2:] - corners[idx], axis=1)
            er = np.linalg.norm(pr[:, :2] / pr[:, 2:] - tracked[idx], axis=1)
        ok &= (np.maximum(el, er) <= self.t.max_reprojection_px)
        return idx[ok], X[ok], tracked[idx[ok]]
