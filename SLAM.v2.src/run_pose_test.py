"""Estimate one relative pose; ground truth is used only for evaluation."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from dataset import KittiDataset
from features import detect_orb
from stereo import stereo_model_from_kitti_calibration
from odometry import estimate_motion, stereo_correspondences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument('--sequence', default='00')
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--results-dir', default=str(Path(__file__).resolve().parents[1] / 'results'))
    args = parser.parse_args()
    if args.frame < 0:
        parser.error('--frame must be nonnegative')
    dataset = KittiDataset(args.data_root)
    seq = dataset.sequence(args.sequence)
    left_paths = dataset.left_image_paths(args.sequence)
    right_paths = dataset.right_image_paths(args.sequence)
    if args.frame + 1 >= len(left_paths):
        parser.error('Need a subsequent left frame')
    if [p.name for p in left_paths] != [p.name for p in right_paths]:
        raise ValueError('Left/right filenames must match exactly')
    calibration = dataset.load_calibration(args.sequence)
    model = stereo_model_from_kitti_calibration(calibration)
    intrinsic = calibration['P0'][:, :3].copy()
    # This milestone assumes KITTI P0 = K[I|0] and matching rectified intrinsics.
    if not np.allclose(calibration['P0'][:, 3], 0) or not np.allclose(intrinsic, calibration['P1'][:, :3]):
        raise ValueError('Expected KITTI rectified P0/P1 with shared intrinsics and zero P0 translation')
    left = dataset.load_left_image(args.sequence, args.frame)
    right = dataset.load_right_image(args.sequence, args.frame)
    following = dataset.load_left_image(args.sequence, args.frame + 1)
    ka, da = detect_orb(left, 3000)
    kr, dr = detect_orb(right, 3000)
    kb, db = detect_orb(following, 3000)
    points, pixels, paired = stereo_correspondences(
        (ka, da), (kr, dr), (kb, db), model, intrinsic
    )
    transform, mask, errors = estimate_motion(points, pixels, intrinsic)
    # PnP maps points previous -> next. Camera displacement requires its inverse.
    displacement = np.linalg.inv(transform)
    report = {
        'sequence': args.sequence, 'frame': args.frame,
        'correspondences': len(paired), 'inliers': int(mask.sum()),
        'median_inlier_reprojection_px': float(np.median(errors[mask])),
        'T_next_previous': transform.tolist(),
        'T_previous_next': displacement.tolist(),
        'camera_displacement_m': displacement[:3, 3].tolist(),
    }
    if seq.poses_file is not None:
        rows = np.loadtxt(seq.poses_file, ndmin=2)
        if rows.shape[1] != 12 or len(rows) != len(left_paths):
            raise ValueError('Ground-truth rows must have 12 values and align with images')
        poses = np.tile(np.eye(4), (len(rows), 1, 1))
        poses[:, :3, :] = rows.reshape(-1, 3, 4)
        expected = np.linalg.inv(poses[args.frame]) @ poses[args.frame + 1]
        report['ground_truth_displacement_m'] = expected[:3, 3].tolist()
        report['translation_error_m'] = float(np.linalg.norm(displacement[:3, 3] - expected[:3, 3]))
        cosine = (np.trace(displacement[:3, :3].T @ expected[:3, :3]) - 1) / 2
        report['rotation_error_deg'] = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    output = Path(args.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    prefix = f'sequence_{args.sequence}_pose_{args.frame:06d}'
    for label, selected in [('before', paired), ('after', [m for m, keep in zip(paired, mask) if keep])]:
        picture = cv2.drawMatches(left, ka, following, kb, selected[:150], None, flags=2)
        if not cv2.imwrite(str(output / f'{prefix}_{label}_ransac.png'), picture):
            raise RuntimeError('Failed to save match visualization')
    (output / f'{prefix}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
