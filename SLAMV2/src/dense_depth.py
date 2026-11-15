"""Dense stereo depth (SGBM) on rectified pairs, and depth-map -> 3D points.

Rectified projection: u_right = u_left + P_right[0,3] / Z, so the signed disparity
u_left - u_right = -P_right[0,3] / Z. KITTI-style rigs have P_right[0,3] < 0 and
positive disparity. This OV9281 rig has P_right[0,3] > 0 (right/ camera on the -X
side), so disparity is negative. SGBM only searches u_right = u_left - d with
d >= 0, so for that sign both images are mirrored horizontally: in mirrored
coordinates the disparity becomes positive, and the result is mirrored back.
No abs() is applied to measured disparities.
"""

import cv2
import numpy as np


class DenseStereo:
    name = 'sgbm_3way_clahe'

    def __init__(self, projection_left, projection_right, valid_left=None, num_disparities=128,
                 block_size=5, min_depth_m=.3, max_depth_m=6.0):
        projection_left = np.asarray(projection_left, float)
        projection_right = np.asarray(projection_right, float)
        if not np.allclose(projection_left[:, 3], 0) or not np.allclose(projection_left[:, :3], projection_right[:, :3]):
            raise ValueError('Expected rectified projections sharing intrinsics, left at the origin')
        if not np.isclose(projection_right[1, 3], 0) or np.isclose(projection_right[0, 3], 0):
            raise ValueError('Expected a horizontal rectified baseline')
        self.focal_baseline = abs(float(projection_right[0, 3]))  # f * |b| in px * m
        self.mirror = projection_right[0, 3] > 0
        self.intrinsic = projection_left[:, :3].copy()
        self.valid_left = valid_left
        self.min_depth_m, self.max_depth_m = float(min_depth_m), float(max_depth_m)
        self.num_disparities = int(num_disparities)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        channels = 1
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=self.num_disparities, blockSize=block_size,
            P1=8 * channels * block_size ** 2, P2=32 * channels * block_size ** 2,
            uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def disparity_magnitude(self, left, right):
        """|u_left - u_right| in px (float32), NaN where SGBM found no match."""
        left, right = self.clahe.apply(left), self.clahe.apply(right)
        if self.mirror:
            left, right = cv2.flip(left, 1), cv2.flip(right, 1)
        disparity = self.matcher.compute(left, right).astype(np.float32) / 16
        if self.mirror:
            disparity = cv2.flip(disparity, 1)
        disparity[disparity <= 0] = np.nan
        return disparity

    def depth(self, left, right):
        """Depth along the rectified-left optical axis in meters; NaN where invalid."""
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = self.focal_baseline / self.disparity_magnitude(left, right)
        depth[(depth < self.min_depth_m) | (depth > self.max_depth_m)] = np.nan
        if self.valid_left is not None:
            depth[~self.valid_left] = np.nan
        return depth


def shift_right_image(right, offset_px):
    """Remove a constant rectified disparity offset c from d = u_left - u_right.

    With a measured model d_measured = c + d_true (check_disparity_offset.py), moving the
    right image content by +c px along rows gives u_left - u_right' = d_true. Linear
    interpolation; the c-wide strip that enters at the border is black (no match there).
    This is an experimental correction from a self-consistency estimate, not a calibration.
    """
    if not offset_px:
        return right
    return cv2.warpAffine(right, np.float32([[1, 0, offset_px], [0, 1, 0]]), right.shape[::-1],
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rectified_valid_mask(map_x, map_y, size):
    """Pixels whose remap source lies inside the raw image (no black border)."""
    width, height = size
    return (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)


def depth_to_points(depth, image, intrinsic, stride=4):
    """Back-project every stride-th valid pixel: X = (u - cx) Z / fx, Y = (v - cy) Z / fy."""
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[v, u]
    keep = np.isfinite(z)
    u, v, z = u[keep].astype(float), v[keep].astype(float), z[keep].astype(float)
    k = np.asarray(intrinsic, float)
    points = np.column_stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z])
    return points, image[v.astype(int), u.astype(int)].copy()


def colorize_depth(depth, near_m=.3, far_m=6.0):
    """Inverse-depth TURBO colormap (near = red), black where invalid. Returns RGB."""
    inverse = (1 / np.where(np.isfinite(depth), depth, np.inf) - 1 / far_m) / (1 / near_m - 1 / far_m)
    scaled = (255 * np.clip(inverse, 0, 1)).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~np.isfinite(depth)] = 0
    return rgb
