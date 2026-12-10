"""Rigid-motion helpers. Poses are 4x4 camera-to-world matrices T_world_camera unless a name says otherwise."""
from __future__ import annotations

import cv2
import numpy as np


class TrackingFailure(RuntimeError):
    """A frame could not be posed (too few tracks or inliers)."""


def make_pose(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = np.ravel(translation)
    return T


def exp_se3(delta: np.ndarray) -> np.ndarray:
    return make_pose(cv2.Rodrigues(np.asarray(delta[:3], float))[0], delta[3:])


def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pose of b expressed in a's frame: inverse(a) @ b."""
    return np.linalg.inv(a) @ b


def pose_difference(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(translation m, rotation deg) between two poses."""
    d = relative(a, b)
    return float(np.linalg.norm(d[:3, 3])), float(np.degrees(np.linalg.norm(cv2.Rodrigues(d[:3, :3])[0])))


def transform_points(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    points = np.asarray(points, float).reshape(-1, 3)
    return points @ pose[:3, :3].T + pose[:3, 3]


def estimate_motion(points_3d, points_2d, K: np.ndarray, reprojection_px: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PnP RANSAC + LM refinement. Returns T_target_source (moves source-camera points into the target camera),
    inlier mask and per-point reprojection errors. Raises TrackingFailure."""
    X = np.asarray(points_3d, np.float64).reshape(-1, 3)
    x = np.asarray(points_2d, np.float64).reshape(-1, 2)
    if len(X) != len(x) or len(X) < 8:
        raise TrackingFailure('need at least 8 paired 3D-2D observations')
    if not np.isfinite(X).all() or not np.isfinite(x).all():
        raise TrackingFailure('non-finite observations')
    cv2.setRNGSeed(0)
    ok, rvec, tvec, idx = cv2.solvePnPRansac(X, x, K, None, iterationsCount=1000, reprojectionError=reprojection_px,
                                             confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or idx is None or len(idx) < 8:
        raise TrackingFailure('PnP RANSAC failed: fewer than 8 inliers')
    idx = idx.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(X[idx], x[idx], K, None, rvec, tvec)
    R = cv2.Rodrigues(rvec)[0]
    projected = cv2.projectPoints(X, rvec, tvec, K, None)[0].reshape(-1, 2)
    errors = np.linalg.norm(projected - x, axis=1)
    inliers = (errors <= reprojection_px) & ((X @ R.T + tvec.ravel())[:, 2] > 0)
    if inliers.sum() < 8:
        raise TrackingFailure('refined pose has fewer than 8 valid inliers')
    return make_pose(R, tvec), inliers, errors


def path_length(positions: np.ndarray) -> float:
    positions = np.asarray(positions).reshape(-1, 3)
    return float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))) if len(positions) > 1 else 0.0
