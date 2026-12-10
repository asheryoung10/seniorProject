"""Loop closure for this project's own KITTI stereo VO (no ORB-SLAM3), scored against ground truth.

    python3 src/run_kitti_loop_closure.py --data-root "/Users/kyuwonhwang/Downloads/Capstone Project Data" \
        --sequence 00 --vo-poses results/kitti00_vo_full_baseline/estimated_poses.txt \
        --output results/kitti00_vo_loop_closure

Uses the same modules as the stereo_export loop closure:
- keyframes every --keyframe-step frames: ORB (3000) on the left image, stereo depth from
  ORB matches with the right image (2-80 m, as in run_kitti_vo.py), thumbnail descriptor;
- odometry edges: the VO's relative pose between consecutive keyframes;
- loops: loop_closure.detect_loops (thumbnail shortlist, two-way stereo PnP with the
  same gates as on stereo_export: >= 30 inliers, >= 40%, forward/reverse within 0.10 m / 3 deg);
- pose_graph.PoseGraph (SE(3), Levenberg-Marquardt, Huber on loop edges);
- every frame then follows its preceding keyframe rigidly.
Ground truth is read only after optimisation, for evaluation (first-frame coordinates,
no alignment or scale fitting, as in run_kitti_vo.py).

Outputs: optimized_poses.txt (KITTI format, one row per VO frame), loops.json, summary.json,
trajectory.png (ground truth, VO, VO + loop closure).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from dataset import KittiDataset
from evaluation import relative_ground_truth, trajectory_metrics
from features import detect_orb, match_orb
from loop_closure import detect_loops, thumbnail_descriptor
from pose_graph import PoseGraph, relative
from stereo import estimate_sparse_stereo_depth, stereo_model_from_kitti_calibration


def stereo_keyframe(left, right, model, intrinsic):
    """ORB features of the left image and {keypoint index: 3D point in the left camera}."""
    features, right_features = detect_orb(left, 3000), detect_orb(right, 3000)
    depth = estimate_sparse_stereo_depth(features[0], right_features[0],
                                         match_orb(features[1], right_features[1], 3000), model)
    inverse = np.linalg.inv(intrinsic)
    points = {m.queryIdx: z * inverse @ [*features[0][m.queryIdx].pt, 1.0]
              for m, z in zip(depth.filtered_matches, depth.depths_m) if 2 <= z <= 80}
    return features, points


def propagate(frames, vo_poses, graph):
    """Every frame keeps its VO offset from the latest optimised keyframe at or before it."""
    keys = np.array(sorted(graph.poses))
    out = np.empty_like(vo_poses)
    for frame in frames:
        anchor = keys[np.searchsorted(keys, frame, side='right') - 1]
        out[frame] = graph.poses[anchor] @ relative(vo_poses[anchor], vo_poses[frame])
    return out


def plot(truth, vo, optimised, loops, keyframe_frames, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    if truth is not None:
        axis.plot(truth[:, 0, 3], truth[:, 2, 3], color='black', lw=1.6, label='KITTI ground truth')
    axis.plot(vo[:, 0, 3], vo[:, 2, 3], color='tab:red', lw=1, alpha=.6, label='own VO (input)')
    axis.plot(optimised[:, 0, 3], optimised[:, 2, 3], color='tab:blue', lw=1.4, label='own VO + own loop closure')
    for loop in loops:
        a, b = keyframe_frames[loop['a']], keyframe_frames[loop['b']]
        axis.plot(optimised[[a, b], 0, 3], optimised[[a, b], 2, 3], color='tab:green', lw=2)
    axis.plot([], [], color='tab:green', lw=2, label=f'verified loops ({len(loops)})')
    axis.set(xlabel='X (m)', ylabel='Z (m)', title='KITTI: this project\'s VO with its own loop closure')
    axis.set_aspect('equal', adjustable='datalim')
    axis.grid(alpha=.3)
    axis.legend(loc='best', fontsize=9)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--sequence', default='00')
    parser.add_argument('--vo-poses', required=True, help='KITTI-format VO poses (run_kitti_vo.py estimated_poses.txt)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--keyframe-step', type=int, default=10)
    parser.add_argument('--min-separation-s', type=float, default=20.0)
    parser.add_argument('--min-inliers', type=int, default=30)
    parser.add_argument('--iterations', type=int, default=100)
    args = parser.parse_args()

    dataset = KittiDataset(args.data_root)
    sequence = dataset.sequence(args.sequence)
    left_paths, right_paths = dataset.left_image_paths(args.sequence), dataset.right_image_paths(args.sequence)
    calibration = dataset.load_calibration(args.sequence)
    intrinsic, model = calibration['P0'][:, :3].copy(), stereo_model_from_kitti_calibration(calibration)
    rows = np.loadtxt(args.vo_poses, ndmin=2)
    vo = np.tile(np.eye(4), (len(rows), 1, 1))
    vo[:, :3] = rows.reshape(-1, 3, 4)
    frames = range(len(vo))  # run_kitti_vo.py stops at a failure, so this is a prefix
    times = np.loadtxt(sequence.sequence_dir / 'times.txt', ndmin=1)[:len(vo)]

    graph, keyframes, keyframe_frames = PoseGraph(), [], []
    chosen = list(range(0, len(vo), args.keyframe_step))
    if chosen[-1] != len(vo) - 1:
        chosen.append(len(vo) - 1)
    for number, frame in enumerate(chosen):
        graph.add_node(frame, vo[frame])
        if number:
            gap = frame - chosen[number - 1]
            graph.add_edge(chosen[number - 1], frame, relative(vo[chosen[number - 1]], vo[frame]),
                           .005 * np.sqrt(gap), .02 * np.sqrt(gap), 'odometry')
        left = cv2.imread(str(left_paths[frame]), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_paths[frame]), cv2.IMREAD_GRAYSCALE)
        features, points = stereo_keyframe(left, right, model, intrinsic)
        if len(points) >= 20:
            keyframes.append(dict(frame=frame, time_s=float(times[frame]), descriptor=thumbnail_descriptor(left),
                                  features=features, points=points))
            keyframe_frames.append(frame)
        if number % 100 == 0:
            print(f'Keyframe {number + 1}/{len(chosen)}', flush=True)

    loops, tried = detect_loops(keyframes, intrinsic, args.min_separation_s, min_inliers=args.min_inliers)
    for loop in loops:
        graph.add_edge(keyframe_frames[loop['a']], keyframe_frames[loop['b']], loop['z'], .02, .05, 'loop',
                       robust=True)
    print(f'{len(loops)} verified loops out of {tried} candidates; optimising {len(graph.poses)} nodes', flush=True)
    history = graph.optimize(iterations=args.iterations)
    optimised = propagate(frames, vo, graph)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / 'optimized_poses.txt', optimised[:, :3].reshape(-1, 12), fmt='%.10e')
    (output / 'loops.json').write_text(json.dumps(
        [dict(frame_a=keyframe_frames[l['a']], frame_b=keyframe_frames[l['b']],
              **{k: v for k, v in l.items() if k not in ('a', 'b', 'z')}) for l in loops], indent=2) + '\n')

    # Ground truth only from here on: evaluation, never an input.
    truth, before, after = None, None, None
    if sequence.poses_file is not None:
        gt = np.loadtxt(sequence.poses_file, ndmin=2)
        full = np.tile(np.eye(4), (len(gt), 1, 1))
        full[:, :3] = gt.reshape(-1, 3, 4)
        truth = relative_ground_truth(full, 0, len(vo))
        before, after = trajectory_metrics(vo, truth), trajectory_metrics(optimised, truth)
    plot(truth, vo, optimised, loops, keyframe_frames, output / 'trajectory.png')
    summary = dict(system="this project's Python stereo VO + own pose-graph loop closure (no ORB-SLAM3)",
                   sequence=args.sequence, vo_poses=str(Path(args.vo_poses).resolve()), frames=len(vo),
                   keyframe_step=args.keyframe_step, keyframe_nodes=len(graph.poses),
                   place_recognition_keyframes=len(keyframes), loop_candidates_verified=tried, loops=len(loops),
                   cost_first_last=[history[0], history[-1]], iterations_run=len(history) - 1,
                   vo_only=before, with_loop_closure=after)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
