"""Camera-to-world geometry and a bounded display map of stereo/PnP inliers."""

from pathlib import Path

import numpy as np


def transform_points(points, world_camera):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    pose = np.asarray(world_camera, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('Expected a finite 4x4 camera-to-world pose')
    return points @ pose[:3, :3].T + pose[:3, 3]


def inlier_observations(points, mask, world_camera, keypoints, matches, image):
    """Points belong to the previous camera, so use its pose, not the next pose."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(points),) or len(matches) != len(points):
        raise ValueError('Point, match and inlier counts must agree')
    chosen = np.flatnonzero(mask)
    pixels = np.array([keypoints[matches[i].queryIdx].pt for i in chosen], float).reshape(-1, 2)
    x = np.clip(np.rint(pixels[:, 0]).astype(int), 0, image.shape[1] - 1)
    y = np.clip(np.rint(pixels[:, 1]).astype(int), 0, image.shape[0] - 1)
    return transform_points(points[mask], world_camera), image[y, x].copy()


def camera_frustum(pose, intrinsic, image_size, depth):
    width, height = image_size
    pixels = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], float)
    corners = np.linalg.solve(intrinsic, pixels.T).T * depth
    vertices = transform_points(np.vstack([np.zeros((1, 3)), corners]), pose)
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    return np.asarray([[vertices[a], vertices[b]] for a, b in edges])


class SparsePointMap:
    def __init__(self, voxel_size=.15, max_points=20000):
        if voxel_size <= 0 or max_points < 1:
            raise ValueError('Positive voxel size and point limit required')
        self.voxel_size = float(voxel_size)
        self.max_points = int(max_points)
        self.voxels = {}

    def clear(self):
        self.voxels.clear()

    def add(self, points, intensities):
        points = np.asarray(points, float).reshape(-1, 3)
        intensities = np.asarray(intensities, np.uint8).reshape(-1)
        if len(points) != len(intensities):
            raise ValueError('Each point must have one intensity')
        valid = np.isfinite(points).all(axis=1)
        points, intensities = points[valid], intensities[valid]
        keys = np.floor(points / self.voxel_size).astype(np.int64)
        # First point per voxel wins, in arrival order (dense frames add ~10k points each).
        _, first = np.unique(keys, axis=0, return_index=True)
        for index in np.sort(first):
            cell = tuple(keys[index])
            if cell not in self.voxels:
                self.voxels[cell] = (*points[index], int(intensities[index]))
        while len(self.voxels) > self.max_points:
            del self.voxels[next(iter(self.voxels))]

    def arrays(self):
        rows = np.array(list(self.voxels.values()), float).reshape(-1, 4)
        return rows[:, :3], rows[:, 3].astype(np.uint8)

    def export_ply(self, path):
        points, intensities = self.arrays()
        colors = np.repeat(intensities[:, None], 3, axis=1)
        with Path(path).open('w', encoding='ascii') as stream:
            stream.write('ply\nformat ascii 1.0\n')
            stream.write(f'element vertex {len(points)}\n')
            stream.write('property float x\nproperty float y\nproperty float z\n')
            stream.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
            np.savetxt(stream, np.column_stack([points, colors]), fmt=['%.6f'] * 3 + ['%d'] * 3)
