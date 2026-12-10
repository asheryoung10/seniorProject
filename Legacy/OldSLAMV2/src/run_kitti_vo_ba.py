"""KITTI stereo VO with local map + windowed bundle adjustment (ba_odometry.py), scored against ground truth.

    python3 src/run_kitti_vo_ba.py --data-root "/Users/kyuwonhwang/Downloads/Capstone Project Data" \
        --sequence 00 --results-dir results/kitti00_vo_ba [--frames 500] \
        [--compare results/kitti00_vo_full_baseline/estimated_poses.txt]

Writes estimated_poses.txt (KITTI format, first camera = origin), frame_metrics.csv,
summary.json and trajectory.png. Ground truth is read only after tracking, for scoring:
first-frame RMSE (as run_kitti_vo.py) and the KITTI benchmark drift (evaluation.kitti_relative_errors).
--compare scores another pose file (e.g. the frame-to-frame VO) on the same frames.
Tracking stops at the first frame that cannot be tracked; the valid prefix is saved.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ba_odometry import StereoBAOdometry, TrackingLost
from dataset import KittiDataset
from evaluation import kitti_relative_errors, relative_ground_truth, trajectory_metrics


def load_poses(path, count):
    rows = np.loadtxt(path, ndmin=2)[:count]
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3] = rows.reshape(-1, 3, 4)
    return poses


def score(estimated, truth):
    return dict(trajectory_metrics(estimated, truth), **kitti_relative_errors(estimated, truth))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--sequence', default='00')
    parser.add_argument('--frames', type=int, help='Default: the whole sequence')
    parser.add_argument('--results-dir', required=True)
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--max-depth', type=float, default=80.0, help='Stereo depth limit for new points (m)')
    parser.add_argument('--no-bucketing', action='store_true', help='Plain ORB instead of a 4x8 grid spread')
    parser.add_argument('--refine-stereo', action='store_true', help='Sub-pixel stereo columns')
    parser.add_argument('--compare', help='Another KITTI-format pose file to score on the same frames')
    args = parser.parse_args()

    dataset = KittiDataset(args.data_root)
    sequence = dataset.sequence(args.sequence)
    left_paths, right_paths = dataset.left_image_paths(args.sequence), dataset.right_image_paths(args.sequence)
    count = min(args.frames or len(left_paths), len(left_paths))
    calibration = dataset.load_calibration(args.sequence)
    intrinsic = calibration['P0'][:, :3].copy()
    first = cv2.imread(str(left_paths[0]), cv2.IMREAD_GRAYSCALE)
    odometry = StereoBAOdometry(intrinsic, -calibration['P1'][0, 3], first.shape[::-1], window=args.window, depth_range=(2.0, args.max_depth),
                                bucketing=not args.no_bucketing, refine_stereo=args.refine_stereo)
    rows, status, started = [], 'complete', time.time()
    for frame in range(count):
        left = cv2.imread(str(left_paths[frame]), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_paths[frame]), cv2.IMREAD_GRAYSCALE)
        tick = time.time()
        try:
            _, info = odometry.process(frame, left, right)
        except TrackingLost as error:
            status = f'tracking lost: {error}'
            break
        info['compute_ms'] = 1000 * (time.time() - tick)
        rows.append(info)
        if frame % 100 == 0:
            print(f'frame {frame}/{count}  {info.get("pose_source")}  map {info["map_points"]}  '
                  f'BA obs {info.get("ba_observations", 0)}  {info["compute_ms"]:.0f} ms', flush=True)
    estimated = np.array([odometry.poses[f] for f in odometry.frames])

    output = Path(args.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / 'estimated_poses.txt', estimated[:, :3].reshape(-1, 12), fmt='%.10e')
    names = sorted({key for row in rows for key in row})
    with (output / 'frame_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)

    # Ground truth only from here on.
    summary = dict(system="this project's stereo VO with local map + windowed bundle adjustment",
                   sequence=args.sequence, frames_requested=count, frames_tracked=len(estimated), status=status,
                   window=args.window, max_depth_m=args.max_depth, bucketing=not args.no_bucketing,
                   refine_stereo=args.refine_stereo, seconds=time.time() - started,
                   median_compute_ms=float(np.median([r['compute_ms'] for r in rows])),
                   pose_sources={s: sum(r.get('pose_source') == s for r in rows)
                                 for s in {r.get('pose_source') for r in rows}})
    truth = None
    if sequence.poses_file is not None:
        gt = load_poses(sequence.poses_file, len(estimated))
        truth = relative_ground_truth(gt, 0, len(estimated))
        summary['ba_vo'] = score(estimated, truth)
        if args.compare:
            other = load_poses(args.compare, len(estimated))
            summary['compared'] = dict(poses=str(Path(args.compare).resolve()), **score(other, truth))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    if truth is not None:
        axis.plot(truth[:, 0, 3], truth[:, 2, 3], color='black', lw=1.6, label='KITTI ground truth')
    if args.compare:
        other = load_poses(args.compare, len(estimated))
        axis.plot(other[:, 0, 3], other[:, 2, 3], color='tab:red', lw=1, alpha=.6, label='frame-to-frame VO')
    axis.plot(estimated[:, 0, 3], estimated[:, 2, 3], color='tab:blue', lw=1.4, label='VO + windowed BA')
    axis.set(xlabel='X (m)', ylabel='Z (m)', title=f'KITTI {args.sequence}: {len(estimated)} frames')
    axis.set_aspect('equal', adjustable='datalim')
    axis.grid(alpha=.3)
    axis.legend(fontsize=9)
    figure.savefig(output / 'trajectory.png', dpi=130)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
