"""Open the room_v2 result in Open3D with separate, toggleable layers.

    python3 experiments/room_v2/view_room_v2.py                      # measured mesh + plane layers
    python3 experiments/room_v2/view_room_v2.py --frame 300          # start at the camera of recording frame 300
    python3 experiments/room_v2/view_room_v2.py --measured-only

Layers (tick boxes in the Open3D side panel):
  Measured points          multi-frame stereo points (measured_points.ply, dense_points.py); shown by default when present.
  Measured mesh            TSDF surface from stereo depth, photo-coloured. Nothing inferred.
  Measured mesh (smoothed) same surface after Taubin smoothing; hidden by default.
  Plane: supported         flat cells that contain measurements (blue = vertical, tan = floor).
  Plane: gap fill          red cells: holes narrower than 40 cm inside a supported plane. Not measured.
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

DEFAULT = Path(__file__).resolve().parents[2] / 'results/ninja_room_scan_v2/final'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', type=Path, default=DEFAULT)
    parser.add_argument('--frame', type=int, help='Start at the nearest fused recording frame')
    parser.add_argument('--measured-only', action='store_true')
    parser.add_argument('--check', action='store_true', help='Load every layer and print its size without opening a window')
    args = parser.parse_args()
    layers = [('Measured mesh', 'measured_mesh.ply', True), ('Measured mesh (smoothed)', 'measured_mesh_smooth.ply', False)]
    if not args.measured_only:
        layers += [('Plane: supported', 'planes_supported.ply', True), ('Plane: gap fill (not measured)', 'planes_gap_filled.ply', True)]
    objects = []
    points_file = args.dir / 'measured_points.ply'
    if points_file.is_file():
        cloud = o3d.io.read_point_cloud(str(points_file))
        objects.append(dict(name='Measured points (multi-frame stereo)', geometry=cloud, is_visible=True))
        print(f'Measured points: {len(cloud.points)} points', flush=True)
        layers[0] = ('Measured mesh', 'measured_mesh.ply', False)  # points shown by default; tick the mesh to compare
    for name, file, visible in layers:
        mesh = o3d.io.read_triangle_mesh(str(args.dir / file))
        if not mesh.has_triangles():
            if file == 'measured_mesh.ply':
                parser.error(f'{args.dir / file} is missing or empty')
            print(f'{name}: none', flush=True); continue
        mesh.compute_vertex_normals()
        objects.append(dict(name=name, geometry=mesh, is_visible=visible))
        print(f'{name}: {len(mesh.triangles)} triangles, {mesh.get_surface_area():.1f} m^2', flush=True)
    poses = np.loadtxt(args.dir / 'poses.txt', ndmin=2).reshape(-1, 3, 4)
    ids = np.loadtxt(args.dir / 'frame_ids.txt', dtype=int, ndmin=1)
    first = next(o['geometry'] for o in objects if isinstance(o['geometry'], o3d.geometry.TriangleMesh))
    points = np.asarray(first.vertices)
    up = -poses[:, :, 1].mean(axis=0); up /= np.linalg.norm(up)
    if args.frame is not None:
        pick = int(np.argmin(np.abs(ids - args.frame)))
        eye, target, up = poses[pick][:, 3], poses[pick][:, 3] + poses[pick][:, 2], -poses[pick][:, 1]
        print(f'Starting at recording frame {ids[pick]}', flush=True)
    else:
        target = np.median(points, axis=0)
        away = poses[:, :, 3].mean(axis=0) - target; away -= (away @ up) * up; away /= np.linalg.norm(away)
        span = float(np.linalg.norm(np.ptp(np.percentile(points, [5, 95], axis=0), axis=0)))
        eye = target + .85 * span * away + .65 * span * up
    if args.check:
        return
    o3d.visualization.draw(objects, title='room_v2: measured surface and separate plane layers', lookat=target, eye=eye, up=up,
                           show_ui=True, bg_color=(.10, .12, .14, 1), near_plane=.05)


if __name__ == '__main__':
    main()
