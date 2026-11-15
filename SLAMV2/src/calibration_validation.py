"""Validate camera geometry before enabling the horizontal stereo VO pipeline."""

import cv2
import numpy as np


def inspect_calibration(model):
    errors, warnings = [], []
    baseline = float(np.linalg.norm(np.asarray(model['T_right_from_left_m'], float)))
    if not np.isfinite(baseline) or baseline <= 0:
        errors.append('Stereo translation does not define a positive finite baseline')
    expected = model.get('expected_baseline_m')
    difference = None
    if expected is not None:
        if not np.isfinite(expected) or expected <= 0:
            errors.append('Expected baseline must be positive and finite')
        else:
            difference = abs(baseline - expected) / expected * 100
            if difference > 25:
                errors.append(f'Baseline {baseline:.6f} m differs from measured {expected:.6f} m by {difference:.1f}%')
    for side in ['left', 'right']:
        k = np.asarray(model[f'K_{side}'], float)
        rotation = np.asarray(model[f'R_rect_{side}'], float)
        projection = np.asarray(model[f'P_rect_{side}'], float)
        distortion = np.asarray(model[f'D_{side}'], float)
        if k.shape != (3,3) or rotation.shape != (3,3) or projection.shape != (3,4):
            raise ValueError(f'Invalid matrix dimensions for {side}')
        if not all(np.isfinite(value).all() for value in [k, rotation, projection, distortion]):
            raise ValueError(f'Non-finite calibration values for {side}')
        if min(k[0,0], k[1,1], projection[0,0], projection[1,1]) <= 0:
            errors.append(f'Non-positive focal length for {side}')
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
            errors.append(f'Rectification matrix for {side} is not a rotation')
        roi = model.get(f'roi_{side}')
        if roi is not None and (roi[2] <= 0 or roi[3] <= 0):
            errors.append(f'{side} valid-pixel ROI is empty')
    pl = np.asarray(model['P_rect_left'], float)
    pr = np.asarray(model['P_rect_right'], float)
    offset = pr[:2,3] / np.diag(pr)[:2] - pl[:2,3] / np.diag(pl)[:2]
    axis = 'vertical' if abs(offset[1]) > abs(offset[0]) else 'horizontal'
    if axis != 'horizontal':
        errors.append('Projection matrices describe vertical stereo; current VO requires horizontal epipolar matching')
    if np.linalg.norm(offset) < 1e-8:
        errors.append('Rectified projection matrices have no usable stereo offset')
    ratio = float(np.asarray(model['K_left'])[0,0] / np.asarray(model['K_right'])[0,0])
    if max(ratio, 1 / ratio) > 1.5:
        warnings.append(f'Left/right focal lengths differ by a factor of {max(ratio, 1/ratio):.2f}; confirm lenses and calibration views')
    if model.get('selected_pairs', 20) < 10:
        warnings.append('Fewer than 10 calibration pairs; independent validation is especially important')
    return dict(baseline_m=baseline, expected_baseline_m=expected,
                baseline_difference_percent=difference, rectified_disparity_axis=axis,
                vo_allowed=not errors, errors=errors, warnings=warnings)


def require_usable_calibration(model):
    report = inspect_calibration(model)
    if not report['vo_allowed']:
        raise ValueError('Calibration rejected for VO: ' + '; '.join(report['errors']))
    return report


def rectification_maps(model):
    maps = []
    for side in ['left', 'right']:
        maps.append(cv2.initUndistortRectifyMap(
            np.asarray(model[f'K_{side}'], float), np.asarray(model[f'D_{side}'], float),
            np.asarray(model[f'R_rect_{side}'], float), np.asarray(model[f'P_rect_{side}'], float),
            tuple(model['image_size']), cv2.CV_32FC1))
    return maps
