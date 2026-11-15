"""Refine stereo R and T direction from natural-scene matches of one recording.

K, D and the baseline length |T| stay fixed: only the relative rotation (3 DOF)
and the direction of T (2 DOF) change. Metric scale therefore still comes from
the supplied checkerboard calibration, never from this scene.

Convention (OpenCV stereoCalibrate): X_right = R @ X_left + T.
"""

from datetime import datetime, timezone

import cv2
import numpy as np


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def sampson_px(rotation, translation, left_norm, right_norm, focal_px):
    """First-order epipolar distance, converted from normalized units to pixels."""
    essential = skew(translation) @ rotation
    a = np.c_[left_norm, np.ones(len(left_norm))]
    b = np.c_[right_norm, np.ones(len(right_norm))]
    ea, etb = a @ essential.T, b @ essential
    numerator = np.sum(b * ea, 1)
    denominator = np.sqrt(ea[:, 0]**2 + ea[:, 1]**2 + etb[:, 0]**2 + etb[:, 1]**2)
    return focal_px * numerator / denominator


def tangent_basis(direction):
    helper = np.array([0, 1.0, 0]) if abs(direction[1]) < .9 else np.array([1.0, 0, 0])
    first = np.cross(direction, helper)
    first /= np.linalg.norm(first)
    return first, np.cross(direction, first)


def apply_update(rotation, translation, delta):
    """delta[:3] rotates R on the right-camera side, delta[3:] tilts T on its sphere."""
    norm = np.linalg.norm(translation)
    direction = translation / norm
    first, second = tangent_basis(direction)
    tilted = direction + delta[3] * first + delta[4] * second
    return cv2.Rodrigues(delta[:3])[0] @ rotation, norm * tilted / np.linalg.norm(tilted)


def refine_extrinsics(left_norm, right_norm, rotation, translation, focal_px,
                      gate_px=8.0, huber_px=1.0, iterations=30):
    """Robust Gauss-Newton on Sampson error. Returns R, T and per-match info."""
    rotation = np.asarray(rotation, float)
    translation = np.asarray(translation, float).ravel()
    initial = sampson_px(rotation, translation, left_norm, right_norm, focal_px)
    # Gate gross mismatches with the supplied model; the expected residual is a few px.
    used = np.abs(initial) <= gate_px
    if used.sum() < 50:
        raise RuntimeError(f'Only {int(used.sum())} matches within {gate_px} px of the supplied model')
    left, right = left_norm[used], right_norm[used]
    for _ in range(iterations):
        residual = sampson_px(rotation, translation, left, right, focal_px)
        weights = np.minimum(1, huber_px / np.maximum(np.abs(residual), 1e-12))
        jacobian = np.empty((len(residual), 5))
        for column in range(5):
            step = np.zeros(5)
            step[column] = 1e-6
            jacobian[:, column] = (sampson_px(*apply_update(rotation, translation, step),
                                              left, right, focal_px) - residual) / 1e-6
        weighted = jacobian * weights[:, None]
        delta = -np.linalg.solve(weighted.T @ jacobian + 1e-9 * np.eye(5), weighted.T @ residual)
        rotation, translation = apply_update(rotation, translation, delta)
        if np.linalg.norm(delta) < 1e-10:
            break
    final = sampson_px(rotation, translation, left_norm, right_norm, focal_px)
    return rotation, translation, dict(initial_px=initial, final_px=final, used=used)


def rectify_like_supplied(model, rotation, translation):
    """Same call that reproduces the supplied R_rect/P_rect: alpha=0, zero disparity."""
    k = [np.asarray(model[f'{name}_{side}'], float) for side in ['left', 'right'] for name in ['K', 'D']]
    r1, r2, p1, p2, q, roi1, roi2 = cv2.stereoRectify(
        k[0], k[1], k[2], k[3], tuple(model['image_size']), rotation, translation.reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    return r1, r2, p1, p2, roi1, roi2


def refined_model(model, rotation, translation, provenance):
    r1, r2, p1, p2, roi1, roi2 = rectify_like_supplied(model, rotation, translation)
    result = dict(model)
    result.update(
        status='scene_refined_extrinsics_not_independently_validated',
        refined_from=provenance,
        refined_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        R_right_from_left=rotation.tolist(),
        T_right_from_left_m=translation.reshape(3, 1).tolist(),
        R_rect_left=r1.tolist(), R_rect_right=r2.tolist(),
        P_rect_left=p1.tolist(), P_rect_right=p2.tolist(),
        roi_left=list(roi1), roi_right=list(roi2))
    return result


def rotation_angle_deg(a, b):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(np.asarray(b) @ np.asarray(a).T)[0])))
