"""Two-frame stereo VO. T_next_previous maps previous-camera points to next."""

import cv2
import numpy as np

from features import match_orb
from stereo import estimate_sparse_stereo_depth


def stereo_correspondences(previous_features, right_features, next_features, model, intrinsic):
    """Join stereo depth and temporal matches using the previous keypoint index."""
    ka, da = previous_features
    kr, dr = right_features
    kb, db = next_features
    depth = estimate_sparse_stereo_depth(ka, kr, match_orb(da, dr, 3000), model)
    depth_by_index = {
        m.queryIdx: z for m, z in zip(depth.filtered_matches, depth.depths_m)
        if 2 <= z <= 80
    }
    paired = [m for m in match_orb(da, db, 3000) if m.queryIdx in depth_by_index]
    points, pixels = [], []
    for match in paired:
        u, v = ka[match.queryIdx].pt
        z = depth_by_index[match.queryIdx]
        points.append(z * np.linalg.solve(intrinsic, [u, v, 1.0]))
        pixels.append(kb[match.trainIdx].pt)
    return np.asarray(points).reshape(-1, 3), np.asarray(pixels).reshape(-1, 2), paired


def accumulate_camera_pose(world_previous, next_previous):
    """PnP moves point coordinates; invert it to move the camera pose."""
    return world_previous @ np.linalg.inv(next_previous)


def estimate_motion(points_3d, points_2d, intrinsic):
    points_3d = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    points_2d = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    if len(points_3d) != len(points_2d) or len(points_3d) < 8:
        raise ValueError("Need at least 8 paired 3D-2D observations")
    if not np.isfinite(points_3d).all() or not np.isfinite(points_2d).all():
        raise ValueError("Observations must be finite")
    cv2.setRNGSeed(0)
    # PnP fits u_next ~ K (R X_previous + t). RANSAC scores pixel errors.
    ok, rvec, tvec, indices = cv2.solvePnPRansac(
        points_3d, points_2d, intrinsic, None,
        iterationsCount=1000, reprojectionError=2.0, confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or indices is None or len(indices) < 8:
        raise RuntimeError("PnP RANSAC failed: fewer than 8 inliers")
    indices = indices.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(
        points_3d[indices], points_2d[indices], intrinsic, None, rvec, tvec
    )
    rotation = cv2.Rodrigues(rvec)[0]
    projected = cv2.projectPoints(points_3d, rvec, tvec, intrinsic, None)[0].reshape(-1, 2)
    errors = np.linalg.norm(projected - points_2d, axis=1)
    positive_depth = (points_3d @ rotation.T + tvec.ravel())[:, 2] > 0
    inliers = (errors <= 2.0) & positive_depth
    if inliers.sum() < 8:
        raise RuntimeError("Refined pose has fewer than 8 valid inliers")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = tvec.ravel()
    return transform, inliers, errors
