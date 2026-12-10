"""Refine the supplied stereo extrinsics on one raw recording and validate on held-out frames.

The input calibration file is read only. Output goes to a new directory:

    python3 src/refine_stereo_export_calibration.py \
        --data-root "/Users/kyuwonhwang/Downloads/stereo_export 2" \
        --calibration-dir results/friend_rectify \
        --output-dir results/stereo_export_2_refined

Training and validation frames are disjoint (every 40th frame, offset by 20).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calibration_validation import inspect_calibration
from stereo_extrinsic_refinement import refine_extrinsics, refined_model, rotation_angle_deg


def raw_matches(left, right):
    """Calibration-time matcher only (SIFT on CLAHE images), not the VO front end."""
    clahe = cv2.createCLAHE(3.0, (8, 8))
    sift = cv2.SIFT_create(3000, contrastThreshold=0.01)
    ka, da = sift.detectAndCompute(clahe.apply(left), None)
    kb, db = sift.detectAndCompute(clahe.apply(right), None)
    if da is None or db is None:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher()
    backward = {m[0].queryIdx: m[0].trainIdx for m in matcher.knnMatch(db, da, 1)}
    good = [m[0] for m in matcher.knnMatch(da, db, 2) if len(m) == 2 and
            m[0].distance < .75 * m[1].distance and backward.get(m[0].trainIdx) == m[0].queryIdx]
    return (np.float64([ka[m.queryIdx].pt for m in good]).reshape(-1, 2),
            np.float64([kb[m.trainIdx].pt for m in good]).reshape(-1, 2))


def collect(root, frame_ids):
    result = []
    for frame in frame_ids:
        left = cv2.imread(str(root / 'left' / f'{frame}.png'), 0)
        right = cv2.imread(str(root / 'right' / f'{frame}.png'), 0)
        if left is None or right is None:
            raise RuntimeError(f'Missing raw pair {frame}')
        result.append((frame, *raw_matches(left, right)))
    return result


def rectified_vertical_stats(model, matches):
    """Rectified v_left - v_right for matches inside the model's own disparity sign."""
    a = lambda key: np.asarray(model[key], float)
    sign = -np.sign(a('P_rect_right')[0, 3])  # expected sign of u_left - u_right
    per_frame, pooled = [], []
    for frame, left, right in matches:
        if len(left) == 0:
            continue
        rl = cv2.undistortPoints(left.reshape(-1, 1, 2), a('K_left'), a('D_left'),
                                 R=a('R_rect_left'), P=a('P_rect_left')).reshape(-1, 2)
        rr = cv2.undistortPoints(right.reshape(-1, 1, 2), a('K_right'), a('D_right'),
                                 R=a('R_rect_right'), P=a('P_rect_right')).reshape(-1, 2)
        dv, du = rl[:, 1] - rr[:, 1], rl[:, 0] - rr[:, 0]
        keep = (np.abs(dv) < 10) & (sign * du > 0) & (np.abs(du) < 200)
        if keep.sum() >= 15:
            per_frame.append(float(np.median(dv[keep])))
            pooled.extend(dv[keep].tolist())
    pooled = np.asarray(pooled)
    per_frame = np.asarray(per_frame)
    return dict(matches=int(len(pooled)), frames=int(len(per_frame)),
                median_dv_px=float(np.median(pooled)),
                median_abs_dv_px=float(np.median(np.abs(pooled))),
                p90_abs_dv_px=float(np.percentile(np.abs(pooled), 90)),
                fraction_abs_dv_le_1_5=float(np.mean(np.abs(pooled) <= 1.5)),
                per_frame_median_dv_mean=float(per_frame.mean()),
                per_frame_median_dv_std=float(per_frame.std()),
                per_frame_median_dv_range=[float(per_frame.min()), float(per_frame.max())])


def normalized(model, matches):
    a = lambda key: np.asarray(model[key], float)
    left = np.vstack([m[1] for m in matches])
    right = np.vstack([m[2] for m in matches])
    return (cv2.undistortPoints(left.reshape(-1, 1, 2), a('K_left'), a('D_left')).reshape(-1, 2),
            cv2.undistortPoints(right.reshape(-1, 1, 2), a('K_right'), a('D_right')).reshape(-1, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    root = Path(args.data_root).expanduser().resolve()
    source = Path(args.calibration_dir).expanduser().resolve() / 'stereo_calibration.json'
    output = Path(args.output_dir).expanduser().resolve()
    if output == source.parent:
        raise ValueError('Refusing to overwrite the supplied calibration directory')
    model = json.loads(source.read_text())
    if model.get('input_image_state') != 'raw':
        raise ValueError('Refinement needs a calibration for raw images')
    count = len(list((root / 'left').glob('*.png')))
    train = collect(root, range(1, count + 1, 40))
    validation = collect(root, range(21, count + 1, 40))

    focal = float(np.mean([model['K_left'][0][0], model['K_left'][1][1],
                           model['K_right'][0][0], model['K_right'][1][1]]))
    rotation0 = np.asarray(model['R_right_from_left'], float)
    translation0 = np.asarray(model['T_right_from_left_m'], float).ravel()
    rotation, translation, info = refine_extrinsics(*normalized(model, train), rotation0, translation0, focal)
    new = refined_model(model, rotation, translation, str(source))
    new['recording_root'] = str(root)  # refined on this recording, not the supplied model's
    used = info['used']
    report = dict(
        recording=str(root), supplied_calibration=str(source),
        method='Robust Gauss-Newton on Sampson error; K, D and |T| fixed; R (3 DOF) and T direction (2 DOF) refined; '
               'rectified with cv2.stereoRectify(alpha=0, CALIB_ZERO_DISPARITY) as the supplied model was',
        train_frames=[m[0] for m in train], validation_frames=[m[0] for m in validation],
        train_matches=int(len(used)), train_matches_within_gate=int(used.sum()),
        train_sampson_abs_median_px=dict(supplied=float(np.median(np.abs(info['initial_px'][used]))),
                                         refined=float(np.median(np.abs(info['final_px'][used])))),
        rotation_change_deg=rotation_angle_deg(rotation0, rotation),
        translation_direction_change_deg=float(np.degrees(np.arccos(np.clip(
            translation0 @ translation / np.linalg.norm(translation0) / np.linalg.norm(translation), -1, 1)))),
        baseline_m=float(np.linalg.norm(translation)),
        validation_rectified_vertical=dict(supplied=rectified_vertical_stats(model, validation),
                                           refined=rectified_vertical_stats(new, validation)),
        calibration_check=dict(supplied=inspect_calibration(model), refined=inspect_calibration(new)))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'stereo_calibration.json').write_text(json.dumps(new, indent=2))
    (output / 'refinement_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ['train_matches_within_gate', 'train_sampson_abs_median_px',
                                             'rotation_change_deg', 'translation_direction_change_deg',
                                             'baseline_m', 'validation_rectified_vertical']}, indent=2))


if __name__ == '__main__':
    main()
