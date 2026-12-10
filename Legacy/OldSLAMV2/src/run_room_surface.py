"""Fuse one verified pose component into a surface mesh without a GUI context."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from build_global_map import load_component, remove_depth_edges
from dense_depth import DenseStereo, rectified_valid_mask
from export_session import ExportPlaybackSession
from run_tsdf_fusion import integrate_frames, load_segment


def consistent_stereo_depth(left, right, signed_fb, tolerance_px):
    """Keep left depth samples with a compatible reverse disparity at the right pixel."""
    rows, cols = np.nonzero(np.isfinite(left) & (left > 0))
    disparity = signed_fb / left[rows, cols]
    other_cols = np.rint(cols - disparity).astype(int)
    inside = (other_cols >= 0) & (other_cols < right.shape[1])
    rows, cols, other_cols, disparity = (a[inside] for a in (rows, cols, other_cols, disparity))
    reverse = right[rows, other_cols]
    valid = np.isfinite(reverse) & (reverse > 0)
    residual = np.full_like(disparity, np.inf)
    residual[valid] = np.abs(disparity[valid] - signed_fb / reverse[valid])
    keep = residual <= tolerance_px
    output = np.full_like(left, np.nan)
    output[rows[keep], cols[keep]] = left[rows[keep], cols[keep]]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--poses-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--component', type=int)
    source.add_argument('--segment', type=int, help='Use one raw VO segment instead of optimized poses')
    parser.add_argument('--voxel', type=float, default=.025)
    parser.add_argument('--max-depth', type=float, default=5.0)
    parser.add_argument('--num-disparities', type=int, default=128)
    parser.add_argument('--left-right-check-px', type=float, help='Reject depth not supported in the reverse stereo direction')
    parser.add_argument('--frame-step', type=int, default=2)
    parser.add_argument('--first-frame', type=int, help='First source frame ID to include')
    parser.add_argument('--last-frame', type=int, help='Last source frame ID to include')
    parser.add_argument('--min-weight', type=float, default=3.0)
    parser.add_argument('--confirm-camera-setup', action='store_true')
    args = parser.parse_args()
    if args.voxel <= 0 or not .3 < args.max_depth < 65 or args.frame_step < 1 or args.min_weight <= 0:
        parser.error('Expected positive voxel/weight/step and depth between 0.3 and 65 m')
    if args.num_disparities < 16 or args.num_disparities % 16:
        parser.error('Disparity search range must be a positive multiple of 16')
    if args.left_right_check_px is not None and not 0 < args.left_right_check_px < 10:
        parser.error('Reverse disparity tolerance must be between 0 and 10 pixels')

    optimized = args.poses_dir / 'loop_closure/optimized_poses.csv'
    if args.segment is not None:
        label, ids, poses = load_segment(args.poses_dir, args.segment)
        label = label.name
    else:
        label, ids, poses = load_component(optimized, args.component)
    in_range = np.ones(len(ids), bool)
    if args.first_frame is not None:
        in_range &= ids >= args.first_frame
    if args.last_frame is not None:
        in_range &= ids <= args.last_frame
    ids, poses = ids[in_range], poses[in_range]
    if not len(ids):
        parser.error('No poses in the selected source frame range')
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    confirm_camera_setup=args.confirm_camera_setup)
    index = {int(lp.stem): i for i, (_, lp, _) in enumerate(session.pairs)}
    stereo = DenseStereo(session.pl, session.pr, rectified_valid_mask(*session.maps[0], session.size),
                         max_depth_m=args.max_depth, num_disparities=args.num_disparities)
    reverse = None
    if args.left_right_check_px is not None:
        reverse_projection = session.pr.copy()
        reverse_projection[0, 3] *= -1
        reverse = DenseStereo(session.pl, reverse_projection,
                              rectified_valid_mask(*session.maps[1], session.size),
                              max_depth_m=args.max_depth, num_disparities=args.num_disparities)
    clahe = cv2.createCLAHE(2., (8, 8))
    fractions, used_ids, used_poses = [], [], []

    def frames():
        for frame_id, pose in zip(ids[::args.frame_step], poses[::args.frame_step]):
            left, right = session.read_pair(index[int(frame_id)])
            depth = stereo.depth(left, right)
            if reverse is not None:
                depth = consistent_stereo_depth(depth, reverse.depth(right, left),
                                                -session.pr[0, 3], args.left_right_check_px)
            depth = remove_depth_edges(depth)
            fraction = float(np.isfinite(depth).mean())
            if fraction < .02:
                continue
            fractions.append(fraction)
            used_ids.append(int(frame_id))
            used_poses.append(pose)
            if len(used_ids) % 50 == 0:
                print(f'Integrating frame {frame_id} ({len(used_ids)} frames)', flush=True)
            yield depth, clahe.apply(left), pose

    print(f'{label}: {len(ids)} estimated poses, integrating every {args.frame_step} frame(s)', flush=True)
    grid = integrate_frames(frames(), session.intrinsic, args.voxel, args.max_depth)
    if not used_ids:
        raise SystemExit('No usable depth frames')
    mesh = grid.extract_triangle_mesh(weight_threshold=args.min_weight).to_legacy()
    if not mesh.has_triangles():
        raise SystemExit('No surface reached the observation-weight threshold')
    # Remove disconnected specks without filling unobserved surfaces.
    labels, counts, _ = mesh.cluster_connected_triangles()
    keep = np.asarray(counts)[np.asarray(labels)] >= 30
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()
    if not mesh.has_triangles():
        raise SystemExit('No connected surface remained after cleanup')
    mesh.compute_vertex_normals()
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.asarray(mesh.vertex_colors), 0, 1))
    cloud = grid.extract_point_cloud(weight_threshold=args.min_weight).to_legacy()
    cloud.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(cloud.colors), 0, 1))
    args.output.mkdir(parents=True, exist_ok=True)
    if not (o3d.io.write_triangle_mesh(str(args.output / 'mesh.ply'), mesh)
            and o3d.io.write_point_cloud(str(args.output / 'cloud.ply'), cloud)):
        raise RuntimeError('Failed to write surface files')
    np.savetxt(args.output / 'frame_ids.txt', used_ids, fmt='%d')
    np.savetxt(args.output / 'poses.txt', np.asarray(used_poses)[:, :3].reshape(-1, 12))
    report = dict(recording=str(session.root), calibration=args.calibration_dir, pose_source=label,
                  component_poses=len(ids), frames_fused=len(used_ids), frame_step=args.frame_step,
                  voxel_m=args.voxel, max_depth_m=args.max_depth, min_weight=args.min_weight,
                  num_disparities=args.num_disparities,
                  left_right_check_px=args.left_right_check_px,
                  median_valid_depth_fraction=float(np.median(fractions)),
                  mesh_vertices=len(mesh.vertices), mesh_triangles=len(mesh.triangles), cloud_points=len(cloud.points),
                  note='Observed surfaces only; no ground truth or independent metric depth validation.')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
