"""Inspect a saved single-pair surface or multi-frame room reconstruction in Open3D."""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface-dir', required=True, type=Path)
    parser.add_argument('--frame', type=int, help='Start at the nearest fused source frame')
    args = parser.parse_args()
    folder = args.surface_dir
    mesh_path = folder / 'mesh.ply'
    if not mesh_path.exists():
        mesh_path = folder / 'visible_mesh.ply'
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if not mesh.has_triangles():
        parser.error(f'No usable mesh in {folder}')
    mesh.compute_vertex_normals()
    objects = [dict(name='Observed surface', geometry=mesh)]
    cloud_path = folder / ('cloud.ply' if (folder / 'cloud.ply').is_file() else 'visible_surface.ply')
    if cloud_path.is_file():
        objects.append(dict(name='Depth points', geometry=o3d.io.read_point_cloud(str(cloud_path)), is_visible=False))
    pose = np.eye(4)
    if (folder / 'poses.txt').is_file():
        poses = np.loadtxt(folder / 'poses.txt', ndmin=2).reshape(-1, 3, 4)
        ids = np.loadtxt(folder / 'frame_ids.txt', dtype=int, ndmin=1)
        pick = 0 if args.frame is None else int(np.argmin(np.abs(ids - args.frame)))
        pose[:3] = poses[pick]
        if args.frame is not None:
            print(f'Starting from fused frame {ids[pick]}', flush=True)
    elif args.frame is not None:
        parser.error('--frame is only available for multi-frame fusion outputs')

    up = -pose[:3, 1]
    if args.frame is not None:
        eye = pose[:3, 3]
        target = eye + pose[:3, 2]
    else:
        points = np.asarray(mesh.vertices)
        target = np.median(points, axis=0)
        span = np.linalg.norm(np.ptp(np.percentile(points, [5, 95], axis=0), axis=0))
        eye = target + max(span, .2) * (pose[:3, :3] @ [-.5, -.35, -1.1])
    o3d.visualization.draw(objects, title=f'{folder.name}: experimental observed surface',
                           lookat=target, eye=eye, up=up, show_ui=True,
                           bg_color=(.10, .12, .14, 1), near_plane=.05)


if __name__ == '__main__':
    main()
