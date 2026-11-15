"""Build a height-coloured map of a whole KITTI odometry sequence (same method as build_global_map.py).

    python3 src/build_kitti_map.py --data-root "/Users/kyuwonhwang/Downloads/Capstone Project Data" \
        --sequence 00 --poses results/orbslam3_kitti00/CameraTrajectory.txt --pose-label "ORB-SLAM3 stereo" \
        --output results/kitti00_map_orbslam3

--poses is a KITTI-format file (one 3x4 T_world_cam0 row per frame, or a prefix): ORB-SLAM3's
CameraTrajectory.txt, this project's estimated_poses.txt, or KITTI ground truth. Rows
identical to the previous row (how ORB-SLAM3's KITTI export marks lost frames) are skipped.
KITTI images are already rectified (P0/P1, 0.54 m baseline), so SGBM runs on them directly.
Depth, edge removal, voxel views, levelling and colours are build_global_map.py's.

Outputs in --output: map_height.ply, map_intensity.ply, camera_path.ply, views.png, summary.json;
view with src/view_global_map.py --map-dir <output>.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from build_global_map import (VoxelAccumulator, height_colours, level_rotation, remove_depth_edges,
                              render_views, up_direction)
from dataset import KittiDataset
from dense_depth import DenseStereo, depth_to_points


def load_kitti_poses(path, frames):
    rows = np.loadtxt(path, ndmin=2)
    if len(rows) > frames:
        raise ValueError(f'{path} has {len(rows)} rows for {frames} frames; expected one row per frame')
    # Fewer rows: a prefix (run_kitti_vo.py stops at its first tracking failure); only it is mapped.
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3] = rows.reshape(-1, 3, 4)
    repeated = np.r_[False, np.all(rows[1:] == rows[:-1], axis=1)]
    return poses, repeated


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--sequence', default='00')
    parser.add_argument('--poses', required=True, help='KITTI-format pose file, one row per frame')
    parser.add_argument('--pose-label', required=True, help='Where the poses come from (shown in the viewer)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--frame-step', type=int, default=2)
    parser.add_argument('--pixel-stride', type=int, default=3)
    parser.add_argument('--voxel', type=float, default=.2)
    parser.add_argument('--min-disparity', type=float, default=15.0,
                        help='Ignore pixels with smaller disparity (25.7 m with KITTI f*b = 386 px*m)')
    parser.add_argument('--min-views', type=int, default=3)
    parser.add_argument('--edge-relative', type=float, default=.05)
    args = parser.parse_args()

    dataset = KittiDataset(args.data_root)
    left_paths = dataset.left_image_paths(args.sequence)
    right_paths = dataset.right_image_paths(args.sequence)
    calibration = dataset.load_calibration(args.sequence)
    p_left, p_right = calibration['P0'], calibration['P1']
    max_depth = abs(p_right[0, 3]) / args.min_disparity
    stereo = DenseStereo(p_left, p_right, None, num_disparities=128, max_depth_m=max_depth)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    poses, repeated = load_kitti_poses(args.poses, len(left_paths))
    used = [i for i in range(0, len(poses), args.frame_step) if not repeated[i]]
    print(f'{len(used)} frames, depth up to {max_depth:.1f} m, poses: {args.pose_label}', flush=True)

    voxels, valid = VoxelAccumulator(args.voxel), []
    for number, i in enumerate(used):
        left = cv2.imread(str(left_paths[i]), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_paths[i]), cv2.IMREAD_GRAYSCALE)
        depth = stereo.depth(left, right)
        valid.append(float(np.isfinite(depth).mean()))
        depth = remove_depth_edges(depth, args.edge_relative)
        points, intensities = depth_to_points(depth, clahe.apply(left), stereo.intrinsic, args.pixel_stride)
        voxels.add(points @ poses[i][:3, :3].T + poses[i][:3, 3], intensities)
        if number % 250 == 0:
            print(f'Fused {number + 1}/{len(used)} frames', flush=True)
    points, intensities, views = voxels.result(args.min_views)

    path_poses = poses[~repeated]
    up, up_info = up_direction(path_poses)
    rotation = level_rotation(up)
    origin = path_poses[0][:3, 3]
    levelled = (points - origin) @ rotation.T
    centres = (path_poses[:, :3, 3] - origin) @ rotation.T
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(levelled))
    raw_count = len(cloud.points)
    cloud, kept = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    levelled, intensities, views = levelled[kept], intensities[kept], views[kept]
    colours, (low, high) = height_colours(levelled[:, 2])
    cloud.colors = o3d.utility.Vector3dVector(colours)
    grey = o3d.geometry.PointCloud(cloud.points)
    grey.colors = o3d.utility.Vector3dVector(np.repeat(np.clip(intensities / 255, 0, 1)[:, None], 3, axis=1))
    path = o3d.geometry.LineSet(o3d.utility.Vector3dVector(centres),
                                o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(centres) - 1)]))
    path.paint_uniform_color([1, 1, 1])

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output / 'map_height.ply'), cloud)
    o3d.io.write_point_cloud(str(output / 'map_intensity.ply'), grey)
    o3d.io.write_line_set(str(output / 'camera_path.ply'), path)
    render_views(cloud, path, output / 'views.png', size=(1400, 900))
    extent = levelled.max(axis=0) - levelled.min(axis=0)
    summary = dict(recording=f'KITTI odometry {args.sequence}', pose_system=args.pose_label,
                   ground_truth_available=True,  # KITTI's own; these poses may still be estimates
                   poses=str(Path(args.poses).resolve()), frames=len(left_paths), frames_fused=len(used),
                   repeated_pose_rows_skipped=int(repeated.sum()), frame_step=args.frame_step,
                   max_depth_m=max_depth, voxel_m=args.voxel, min_views=args.min_views,
                   pixel_stride=args.pixel_stride, depth_valid_fraction_median=float(np.median(valid)),
                   voxels_after_view_filter=raw_count, points=len(levelled), up=up.tolist(), up_estimate=up_info,
                   height_colour_range_m=[low, high], extent_m_levelled=extent.tolist())
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
