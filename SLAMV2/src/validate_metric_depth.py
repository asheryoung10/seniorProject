"""Check metric stereo depth against tape-measured target distances (never used for fitting).

Each --capture is DISTANCE_M=FOLDER, a short raw stereo export of a roughly
fronto-parallel target at that tape distance:

    python3 src/validate_metric_depth.py --calibration-dir results/ov9281_recalibration_YYYYMMDD \
        --target charuco --charuco-squares 11x8 --square-size-m 0.030 --marker-size-m 0.022 \
        --capture 0.5=~/Downloads/depth_050 --capture 1.0=~/Downloads/depth_100 \
        --capture 2.0=~/Downloads/depth_200 --capture 3.0=~/Downloads/depth_300 \
        --tape-offset-m 0.0 --output results/ov9281_recalibration_YYYYMMDD/depth_validation.json

Reported per capture:
- stereo plane distance: perpendicular distance from the left camera centre to the
  plane fitted through the stereo-triangulated corners (compare with the tape).
- stereo square scale: reconstructed adjacent-corner spacing / known square size.
  This needs no tape: 1.0 means correct metric scale at that distance.
- single-camera PnP plane distance (left intrinsics only), to separate stereo
  errors from intrinsic errors.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calibration_targets import add_target_arguments, read_stereo_export, target_from_args


def load_model(directory):
    model = json.loads((Path(directory).expanduser() / 'stereo_calibration.json').read_text())
    if model.get('units') != 'meters' or model.get('input_image_state', 'raw') != 'raw':
        raise ValueError('Need a metric calibration for raw images')
    return {key: np.asarray(value, float) if isinstance(value, list) and key[:2] in ('K_', 'D_', 'R_', 'P_', 'T_')
            else value for key, value in model.items()}


def plane_distance(points):
    centroid = points.mean(axis=0)
    normal = np.linalg.svd(points - centroid)[2][-1]
    return float(abs(normal @ centroid))


def square_scale(target, ids, points):
    """Median reconstructed / true length over corner pairs exactly one square apart."""
    board = target.object_points(ids)
    gaps = np.linalg.norm(board[:, None] - board[None], axis=2)
    first, second = np.nonzero(np.isclose(gaps, target.square_size_m, rtol=1e-4))
    if not len(first):
        return None
    return float(np.median(np.linalg.norm(points[first] - points[second], axis=1)) / target.square_size_m)


def measure_pair(model, target, left_image, right_image):
    left, right = target.detect(left_image), target.detect(right_image)
    if left is None or right is None:
        return None
    paired = target.pair(left, right)
    if paired is None or len(paired[0]) < 6:
        return None
    ids, left_px, right_px = paired
    rectified = [cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), model[f'K_{side}'],
                                     model[f'D_{side}'], R=model[f'R_rect_{side}'], P=model[f'P_rect_{side}'])
                 .reshape(-1, 2) for px, side in [(left_px, 'left'), (right_px, 'right')]]
    homogeneous = cv2.triangulatePoints(model['P_rect_left'], model['P_rect_right'],
                                        rectified[0].T, rectified[1].T)
    points = (homogeneous[:3] / homogeneous[3]).T @ model['R_rect_left']  # rectified -> left camera
    if not np.all(points[:, 2] > 0):
        return None
    board = target.object_points(ids).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(board, left_px.astype(np.float64), model['K_left'], model['D_left'])
    pnp_points = board @ cv2.Rodrigues(rvec)[0].T + tvec.ravel() if ok else None
    return dict(corners=int(len(ids)), stereo_plane_distance_m=plane_distance(points),
                stereo_mean_depth_m=float(points[:, 2].mean()),
                stereo_square_scale=square_scale(target, ids, points),
                pnp_plane_distance_m=plane_distance(pnp_points) if ok else None,
                rectified_vertical_median_px=float(np.median(np.abs(rectified[0][:, 1] - rectified[1][:, 1]))))


def summarise(rows, tape_m):
    def median(key):
        values = [r[key] for r in rows if r[key] is not None]
        return (float(np.median(values)), float(np.std(values))) if values else (None, None)
    stereo, stereo_std = median('stereo_plane_distance_m')
    pnp, _ = median('pnp_plane_distance_m')
    scale, scale_std = median('stereo_square_scale')
    limit = 2.0 if tape_m <= 1.0 else 4.0
    error = None if stereo is None else 100 * (stereo - tape_m) / tape_m
    return dict(tape_distance_m=tape_m, frames=len(rows),
                stereo_plane_distance_m=stereo, stereo_plane_distance_std_m=stereo_std,
                stereo_error_percent=error,
                pnp_plane_distance_m=pnp, pnp_error_percent=None if pnp is None else 100 * (pnp - tape_m) / tape_m,
                stereo_square_scale=scale, stereo_square_scale_std=scale_std,
                limit_percent=limit, passed=None if error is None else bool(abs(error) <= limit))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--capture', action='append', required=True, help='DISTANCE_M=FOLDER')
    parser.add_argument('--tape-offset-m', type=float, default=0.0,
                        help='added to each tape value to refer it to the lens front/optical centre')
    parser.add_argument('--max-frames', type=int, default=30)
    parser.add_argument('--output')
    add_target_arguments(parser)
    args = parser.parse_args()
    model, target = load_model(args.calibration_dir), target_from_args(args)
    results = []
    for capture in args.capture:
        distance, folder = capture.split('=', 1)
        tape = float(distance) + args.tape_offset_m
        pairs, _ = read_stereo_export(folder)
        chosen = [pairs[i] for i in np.unique(np.linspace(0, len(pairs) - 1, args.max_frames).astype(int))]
        rows = []
        for _, lp, rp in chosen:
            images = [cv2.imread(str(path), 0) for path in [lp, rp]]
            if images[0].shape[::-1] != tuple(model['image_size']):
                raise ValueError(f'{lp} does not match the calibrated image size')
            measured = measure_pair(model, target, *images)
            if measured is not None:
                rows.append(dict(frame_id=int(lp.stem), **measured))
        result = dict(folder=str(Path(folder).expanduser().resolve()), **summarise(rows, tape), per_frame=rows)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != 'per_frame'}), flush=True)
    report = dict(calibration=str(Path(args.calibration_dir).resolve()), target=target.describe(),
                  tape_offset_m=args.tape_offset_m, captures=results,
                  all_passed=all(r['passed'] for r in results),
                  note='Tape distance is to the target plane; compare it with the plane distance.')
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
