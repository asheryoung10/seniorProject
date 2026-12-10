"""Run a short stereo VO trajectory. Stop and save the valid prefix on failure."""

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

from dataset import KittiDataset
from evaluation import relative_ground_truth, rotation_error_deg, save_trajectory_plot, trajectory_metrics
from features import detect_orb
from odometry import accumulate_camera_pose, estimate_motion, stereo_correspondences
from stereo import stereo_model_from_kitti_calibration


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f'Cannot read image: {path}')
    return image


def run(args):
    dataset = KittiDataset(args.data_root)
    seq = dataset.sequence(args.sequence)
    left = dataset.left_image_paths(args.sequence)
    right = dataset.right_image_paths(args.sequence)
    if [p.name for p in left] != [p.name for p in right]:
        raise ValueError('Left/right filenames must match exactly')
    if args.start < 0 or args.frames < 2 or args.start + args.frames > len(left):
        raise ValueError('Requested frame range must exist and contain at least 2 frames')
    selected = left[args.start:args.start + args.frames]
    if any(not p.stem.isdigit() for p in selected):
        raise ValueError('Expected numeric KITTI filenames')
    ids = [int(p.stem) for p in left]
    if ids != list(range(len(left))):
        raise ValueError('Expected contiguous KITTI frame IDs starting at zero')
    calibration = dataset.load_calibration(args.sequence)
    intrinsic = calibration['P0'][:, :3].copy()
    if not np.allclose(calibration['P0'][:, 3], 0) or not np.allclose(intrinsic, calibration['P1'][:, :3]):
        raise ValueError('Expected KITTI shared rectified P0/P1 intrinsics and zero P0 translation')
    model = stereo_model_from_kitti_calibration(calibration)
    estimates = [np.eye(4)]
    metrics = []
    status = 'complete'
    previous = read_image(left[args.start])
    previous_features = detect_orb(previous, 3000)
    for frame in range(args.start, args.start + args.frames - 1):
        row = {'frame_from': frame, 'frame_to': frame + 1, 'status': 'ok',
               'correspondences': 0, 'inliers': 0, 'inlier_ratio': '',
               'median_reprojection_px': '', 'reason': ''}
        try:
            stereo_right = read_image(right[frame])
            following = read_image(left[frame + 1])
            if previous.shape != stereo_right.shape or previous.shape != following.shape:
                raise RuntimeError('Image dimensions changed or stereo dimensions differ')
            next_features = detect_orb(following, 3000)
            points, pixels, paired = stereo_correspondences(
                previous_features, detect_orb(stereo_right, 3000), next_features,
                model, intrinsic,
            )
            row['correspondences'] = len(paired)
            if len(paired) < 30:
                raise RuntimeError('Fewer than 30 usable 3D-2D correspondences')
            transform, mask, errors = estimate_motion(points, pixels, intrinsic)
            row['inliers'] = int(mask.sum())
            row['inlier_ratio'] = float(mask.mean())
            row['median_reprojection_px'] = float(np.median(errors[mask]))
            if mask.sum() < 30 or mask.mean() < 0.3:
                raise RuntimeError('Tracking rejected: fewer than 30 inliers or inlier ratio below 0.3')
            estimates.append(accumulate_camera_pose(estimates[-1], transform))
            previous, previous_features = following, next_features
        except (RuntimeError, cv2.error) as error:
            row.update(status='failed', reason=str(error))
            status = 'tracking_failed'
            metrics.append(row)
            break
        metrics.append(row)
        if (frame - args.start + 1) % 10 == 0:
            print(f'Processed {frame - args.start + 2}/{args.frames} frames', flush=True)

    # Only now read ground truth. It never seeds or corrects the estimator.
    estimates = np.asarray(estimates)
    expected = None
    evaluation_error = None
    if seq.poses_file is not None:
        try:
            rows = np.loadtxt(seq.poses_file, ndmin=2)
            if rows.shape != (len(left), 12) or not np.isfinite(rows).all():
                raise ValueError('Ground-truth shape or values invalid')
            truth = np.tile(np.eye(4), (len(rows), 1, 1))
            truth[:, :3, :] = rows.reshape(-1, 3, 4)
            expected = relative_ground_truth(truth, args.start, len(estimates))
        except (ValueError, OSError) as error:
            evaluation_error = str(error)
    for index, row in enumerate(metrics):
        row['position_error_m'] = ''
        row['relative_translation_error_m'] = ''
        row['relative_rotation_error_deg'] = ''
        if row['status'] == 'ok' and expected is not None:
            row['position_error_m'] = float(np.linalg.norm(estimates[index + 1, :3, 3] - expected[index + 1, :3, 3]))
            predicted_step = np.linalg.inv(estimates[index]) @ estimates[index + 1]
            true_step = np.linalg.inv(expected[index]) @ expected[index + 1]
            row['relative_translation_error_m'] = float(np.linalg.norm(predicted_step[:3, 3] - true_step[:3, 3]))
            row['relative_rotation_error_deg'] = rotation_error_deg(predicted_step, true_step)
    output = Path(args.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / 'estimated_poses.txt', estimates[:, :3, :].reshape(-1, 12), fmt='%.10e')
    if expected is not None:
        np.savetxt(output / 'ground_truth_poses.txt', expected[:, :3, :].reshape(-1, 12), fmt='%.10e')
    elif (output / 'ground_truth_poses.txt').exists():
        # Avoid a stale ground-truth file being mistaken for this run's output.
        raise RuntimeError('Output contains stale ground truth; use a new results directory')
    with (output / 'frame_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    report = {'sequence': args.sequence, 'start_frame': args.start,
              'requested_frames': args.frames, 'estimated_frames': len(estimates),
              'status': status, 'failure': metrics[-1]['reason'] if status != 'complete' else None,
              'evaluation_error': evaluation_error,
              'thresholds': {'min_inliers': 30, 'min_inlier_ratio': 0.3,
                             'reprojection_px': 2.0, 'depth_m': [2, 80]}}
    if expected is not None:
        report.update(trajectory_metrics(estimates, expected))
    # Preserve numerical output even if plotting encounters an environment issue.
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.mplconfig'))
    save_trajectory_plot(estimates, expected, output / 'trajectory.png', status)
    print(json.dumps(report, indent=2))
    print(f'Results: {output.resolve()}')
    return 0 if status == 'complete' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument('--sequence', default='00')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--frames', type=int, default=100, help='Number of images, not transitions')
    parser.add_argument('--results-dir', default=None)
    args = parser.parse_args()
    if args.results_dir is None:
        args.results_dir = str(Path(__file__).resolve().parents[1] / 'results'
                               / f'vo_sequence_{args.sequence}_start_{args.start:06d}')
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
