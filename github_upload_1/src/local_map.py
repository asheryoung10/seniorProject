"""Local map of recent stereo points in world coordinates, tracked by projection.

Each point stores its world position, an ORB descriptor and the last frame it was seen.
Tracking projects the points with a predicted camera pose (constant velocity), keeps
keypoints of the current frame within `radius_px` of each projection, and accepts the
best descriptor match only if Hamming <= 50 and it beats the second best by the ratio
test. Each keypoint is used at most once. The caller then runs PnP with the VO gates.

The map is local: points unseen for `window_frames` frames are dropped, and the map is
cleared whenever a new, unconnected segment starts (its origin is different).
"""

import cv2
import numpy as np


class LocalMap:
    def __init__(self, window_frames=30, max_points=8000, radius_px=20.0, ratio=.8, max_hamming=50):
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

    def add(self, points_world, descriptors, frame_index):
        points_world = np.asarray(points_world, float).reshape(-1, 3)
        descriptors = np.asarray(descriptors, np.uint8).reshape(-1, 32)
        if len(points_world) != len(descriptors):
            raise ValueError('One descriptor per point required')
        self.points = np.vstack([self.points, points_world])
        self.descriptors = np.vstack([self.descriptors, descriptors])
        self.last_seen = np.r_[self.last_seen, np.full(len(points_world), frame_index)]
        if len(self.points) > self.max_points:  # keep the most recently seen
            keep = np.sort(np.argsort(-self.last_seen, kind='stable')[:self.max_points])
            self.points, self.descriptors, self.last_seen = (self.points[keep], self.descriptors[keep],
                                                             self.last_seen[keep])

    def mark_seen(self, indices, frame_index):
        self.last_seen[np.asarray(indices, int)] = frame_index

    def cull(self, frame_index):
        keep = self.last_seen >= frame_index - self.window_frames
        self.points, self.descriptors, self.last_seen = self.points[keep], self.descriptors[keep], self.last_seen[keep]

    def project(self, world_camera, intrinsic, image_size):
        """Pixel positions and a visibility mask for the predicted camera pose."""
        camera_world = np.linalg.inv(world_camera)
        camera = self.points @ camera_world[:3, :3].T + camera_world[:3, 3]
        in_front = camera[:, 2] > .1
        pixels = np.full((len(camera), 2), -1.)
        pixels[in_front] = (camera[in_front] @ np.asarray(intrinsic).T)[:, :2] / camera[in_front, 2:]
        width, height = image_size
        visible = in_front & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        return pixels, visible

    def match(self, features, predicted_world_camera, intrinsic, image_size, radius_scale=1.0,
              return_keypoints=False):
        """Returns (world points, pixel positions, map indices) of guided matches, plus the
        matched keypoint indices when return_keypoints is set."""
        keypoints, descriptors = features
        empty = np.empty((0, 3)), np.empty((0, 2)), np.empty(0, int)
        if return_keypoints:
            empty = (*empty, np.empty(0, int))
        if not len(self.points) or descriptors is None or not len(keypoints):
            return empty
        pixels, visible = self.project(predicted_world_camera, intrinsic, image_size)
        candidates = np.flatnonzero(visible)
        if not len(candidates):
            return empty
        positions = np.float32([k.pt for k in keypoints])
        distance = np.linalg.norm(pixels[candidates, None, :] - positions[None], axis=2)
        mask = (distance <= self.radius_px * radius_scale).astype(np.uint8)
        pairs = self.matcher.knnMatch(self.descriptors[candidates], descriptors, k=2, mask=mask)
        best = {}
        for found in pairs:
            if not found or found[0].distance > self.max_hamming:
                continue
            if len(found) == 2 and found[0].distance > self.ratio * found[1].distance:
                continue
            match = found[0]
            # One keypoint per map point and one map point per keypoint (keep the closest).
            if match.trainIdx not in best or match.distance < best[match.trainIdx].distance:
                best[match.trainIdx] = match
        if not best:
            return empty
        chosen = list(best.values())
        indices = candidates[[m.queryIdx for m in chosen]]
        matched = np.array([m.trainIdx for m in chosen], int)
        if return_keypoints:
            return self.points[indices], positions[matched], indices, matched
        return self.points[indices], positions[matched], indices


_RADIUS = 15
_V, _U = np.mgrid[-_RADIUS:_RADIUS + 1, -_RADIUS:_RADIUS + 1]
_DISC = (_U ** 2 + _V ** 2) <= _RADIUS ** 2


def intensity_centroid_angle(image, x, y):
    """ORB's orientation rule: angle of the intensity centroid in a radius-15 disc (degrees)."""
    x, y = int(round(x)), int(round(y))
    patch = image[y - _RADIUS:y + _RADIUS + 1, x - _RADIUS:x + _RADIUS + 1].astype(float) * _DISC
    return float(np.degrees(np.arctan2((patch * _V).sum(), (patch * _U).sum())) % 360)


def describe_corners(image, corners, indices):
    """ORB descriptors at given corner positions; returns (kept indices, descriptors).

    cv2.ORB.compute keeps a supplied keypoint's angle (-1 means unrotated), so the
    orientation is set first with ORB's own intensity-centroid rule. Without it the
    descriptors would not match keypoints from ORB detection (median Hamming 119).
    Corners closer than 31 px to the border are dropped, as ORB itself does.
    """
    height, width = image.shape
    keypoints = []
    for i in indices:
        x, y = corners[i]
        if 31 <= x < width - 31 and 31 <= y < height - 31:
            keypoints.append(cv2.KeyPoint(float(x), float(y), 31, intensity_centroid_angle(image, x, y),
                                          0, 0, int(i)))
    if not keypoints:
        return np.empty(0, int), np.empty((0, 32), np.uint8)
    keypoints, descriptors = cv2.ORB_create().compute(image, keypoints)
    if descriptors is None:
        return np.empty(0, int), np.empty((0, 32), np.uint8)
    return np.array([k.class_id for k in keypoints], int), descriptors
