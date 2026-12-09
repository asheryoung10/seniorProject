"""Local map of recent stereo points in world coordinates, matched by projection (fallback tracking).

Each point keeps its world position, an ORB descriptor and the last frame it was seen. Matching projects the points with
a predicted camera pose, considers query corners within a radius of each projection, and accepts the best descriptor
match if Hamming <= max_hamming and it passes the ratio test. Points unseen for `window_frames` frames are dropped;
the map is cleared when a new, unconnected odometry segment starts.
"""
from __future__ import annotations

import cv2
import numpy as np

_RADIUS = 15
_V, _U = np.mgrid[-_RADIUS:_RADIUS + 1, -_RADIUS:_RADIUS + 1]
_DISC = (_U ** 2 + _V ** 2) <= _RADIUS ** 2
_ORB = cv2.ORB_create()


def _orientation(image: np.ndarray, x: float, y: float) -> float:
    """ORB's intensity-centroid orientation in a radius-15 disc (degrees)."""
    x, y = int(round(x)), int(round(y))
    patch = image[y - _RADIUS:y + _RADIUS + 1, x - _RADIUS:x + _RADIUS + 1].astype(float) * _DISC
    return float(np.degrees(np.arctan2((patch * _V).sum(), (patch * _U).sum())) % 360)


def describe_corners(image: np.ndarray, corners: np.ndarray, indices) -> tuple[np.ndarray, np.ndarray]:
    """ORB descriptors at given corners, oriented like ORB keypoints. Returns (kept indices, descriptors (K, 32))."""
    h, w = image.shape
    keypoints = []
    for i in indices:
        x, y = corners[i]
        if 31 <= x < w - 31 and 31 <= y < h - 31:
            keypoints.append(cv2.KeyPoint(float(x), float(y), 31, _orientation(image, x, y), 0, 0, int(i)))
    if not keypoints:
        return np.empty(0, int), np.empty((0, 32), np.uint8)
    keypoints, descriptors = _ORB.compute(image, keypoints)
    if descriptors is None:
        return np.empty(0, int), np.empty((0, 32), np.uint8)
    return np.array([k.class_id for k in keypoints], int), descriptors


class LocalMap:
    def __init__(self, window_frames: int = 30, max_points: int = 8000, radius_px: float = 20.0, ratio: float = .8, max_hamming: int = 50):
        self.window_frames, self.max_points = window_frames, max_points
        self.radius_px, self.ratio, self.max_hamming = radius_px, ratio, max_hamming
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.clear()

    def clear(self):
        self.points = np.empty((0, 3))
        self.descriptors = np.empty((0, 32), np.uint8)
        self.last_seen = np.empty(0, int)

    def __len__(self):
        return len(self.points)

    def add(self, points_world: np.ndarray, descriptors: np.ndarray, frame: int):
        self.points = np.vstack([self.points, np.asarray(points_world, float).reshape(-1, 3)])
        self.descriptors = np.vstack([self.descriptors, np.asarray(descriptors, np.uint8).reshape(-1, 32)])
        self.last_seen = np.r_[self.last_seen, np.full(len(points_world), frame)]
        if len(self.points) > self.max_points:
            keep = np.sort(np.argsort(-self.last_seen, kind='stable')[:self.max_points])
            self.points, self.descriptors, self.last_seen = self.points[keep], self.descriptors[keep], self.last_seen[keep]

    def mark_seen(self, indices, frame: int):
        self.last_seen[np.asarray(indices, int)] = frame

    def cull(self, frame: int):
        keep = self.last_seen >= frame - self.window_frames
        self.points, self.descriptors, self.last_seen = self.points[keep], self.descriptors[keep], self.last_seen[keep]

    def match(self, positions: np.ndarray, descriptors: np.ndarray, pose_world_camera: np.ndarray, K: np.ndarray,
              image_size: tuple[int, int], radius_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Guided matches of map points to query corners. Returns (world points, pixel positions, map indices)."""
        empty = np.empty((0, 3)), np.empty((0, 2)), np.empty(0, int)
        if not len(self.points) or not len(positions):
            return empty
        cw = np.linalg.inv(pose_world_camera)
        cam = self.points @ cw[:3, :3].T + cw[:3, 3]
        front = cam[:, 2] > .1
        px = np.full((len(cam), 2), -1.)
        px[front] = (cam[front] @ K.T)[:, :2] / cam[front, 2:]
        w, h = image_size
        visible = np.flatnonzero(front & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h))
        if not len(visible):
            return empty
        dist = np.linalg.norm(px[visible, None, :] - positions[None], axis=2)
        mask = (dist <= self.radius_px * radius_scale).astype(np.uint8)
        best = {}
        for found in self.matcher.knnMatch(self.descriptors[visible], descriptors, k=2, mask=mask):
            if not found or found[0].distance > self.max_hamming:
                continue
            if len(found) == 2 and found[0].distance > self.ratio * found[1].distance:
                continue
            m = found[0]
            if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
                best[m.trainIdx] = m
        if not best:
            return empty
        chosen = list(best.values())
        idx = visible[[m.queryIdx for m in chosen]]
        return self.points[idx], positions[[m.trainIdx for m in chosen]], idx
