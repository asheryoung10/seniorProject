"""Export a point cloud and visible surface mesh from one synchronized stereo pair."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from build_global_map import remove_depth_edges
from dense_depth import DenseStereo, colorize_depth, depth_to_points, rectified_valid_mask
from export_session import ExportPlaybackSession


def surface_triangles(depth, max_relative_jump=.02):
    """Connect valid neighboring depth pixels without bridging holes or depth edges."""
    valid = np.isfinite(depth)
    ids = np.full(depth.shape, -1, np.int32)
    ids[valid] = np.arange(np.count_nonzero(valid), dtype=np.int32)
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    triangles = np.vstack((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
    triangles = triangles[np.all(triangles >= 0, axis=1)]
    z = depth[valid][triangles]
    return triangles[np.ptp(z, axis=1) <= max_relative_jump * z.min(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--frame', type=int, required=True, help='Source image filename stem')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-depth', type=float, default=5.0)
    parser.add_argument('--confirm-camera-setup', action='store_true')
    args = parser.parse_args()
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    confirm_camera_setup=args.confirm_camera_setup)
    index = next((i for i, (_, lp, _) in enumerate(session.pairs) if int(lp.stem) == args.frame), None)
    if index is None:
        parser.error(f'Frame {args.frame} is not in the synchronized recording')
    left, right = session.read_pair(index)
    valid = rectified_valid_mask(*session.maps[0], session.size)
    stereo = DenseStereo(session.pl, session.pr, valid, max_depth_m=args.max_depth)
    depth = stereo.depth(left, right)
    clean = remove_depth_edges(depth)
    points, intensity = depth_to_points(clean, left, stereo.intrinsic, stride=1)
    if not len(points):
        raise SystemExit('No usable depth samples; inspect the stereo alignment before reconstructing.')
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(np.repeat(intensity[:, None] / 255., 3, axis=1))
    args.output.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(args.output / 'visible_surface.ply'), cloud):
        raise RuntimeError('Unable to write point cloud')
    triangles = surface_triangles(clean)
    if len(triangles):
        mesh = o3d.geometry.TriangleMesh(cloud.points, o3d.utility.Vector3iVector(triangles))
        mesh.vertex_colors = cloud.colors
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
        if not o3d.io.write_triangle_mesh(str(args.output / 'visible_mesh.ply'), mesh):
            raise RuntimeError('Unable to write visible surface mesh')
    np.save(args.output / 'depth_m.npy', clean)
    depth_image = cv2.cvtColor(colorize_depth(clean, near_m=.5, far_m=args.max_depth), cv2.COLOR_RGB2BGR)
    panels = [cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) for frame in (left, right)] + [depth_image]
    for panel, label in zip(panels, ('Rectified left', 'Rectified right', 'Valid stereo depth')):
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 31), (20, 20, 20), -1)
        cv2.putText(panel, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(args.output / 'stereo_depth.png'), cv2.hconcat(panels)):
        raise RuntimeError('Unable to write depth preview')
    report = dict(frame=args.frame, recording=str(session.root), calibration=args.calibration_dir,
                  depth_range_m=[stereo.min_depth_m, stereo.max_depth_m],
                  valid_depth_fraction=float(np.isfinite(depth).mean()),
                  retained_depth_fraction=float(np.isfinite(clean).mean()), points=len(points),
                  triangles=len(triangles),
                  depth_percentiles_m=np.percentile(points[:, 2], [10, 50, 90]).tolist(),
                  note='Visible surface only; camera-frame coordinates, no pose tracking or metric validation.')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
