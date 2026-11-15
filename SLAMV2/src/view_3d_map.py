"""Interactive 3D view (Open3D) of a TSDF reconstruction and its camera path.

    python3 src/view_3d_map.py --tsdf-dir results/stereo_export_2_vo_klt_map/tsdf_segment_018

Shows mesh.ply, cloud.ply (fused surface points) and the segment's estimated camera path
with a few camera frusta. Each layer can be toggled in the window's scene panel.
Mouse: left-drag rotates, right-drag (or Ctrl+left) pans, wheel zooms.
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def camera_path(poses, every=15, size=.15):
    centres = poses[:, :3, 3]
    path = o3d.geometry.LineSet(o3d.utility.Vector3dVector(centres),
                                o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(centres) - 1)]))
    path.paint_uniform_color([.85, .1, .1])
    frusta = o3d.geometry.LineSet()
    corners = np.array([[0, 0, 0], [-.6, -.4, 1], [.6, -.4, 1], [.6, .4, 1], [-.6, .4, 1]]) * size
    edges = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    for pose in poses[::every]:
        frustum = o3d.geometry.LineSet(o3d.utility.Vector3dVector(corners @ pose[:3, :3].T + pose[:3, 3]),
                                       o3d.utility.Vector2iVector(edges))
        frusta += frustum
    frusta.paint_uniform_color([.15, .35, .8])
    return path, frusta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tsdf-dir', required=True, help='Folder written by run_tsdf_fusion.py')
    args = parser.parse_args()
    folder = Path(args.tsdf_dir)
    mesh = o3d.io.read_triangle_mesh(str(folder / 'mesh.ply'))
    mesh.compute_vertex_normals()
    cloud = o3d.io.read_point_cloud(str(folder / 'cloud.ply'))
    segment = folder.parent / folder.name.replace('tsdf_', '')
    poses = np.loadtxt(segment / 'estimated_poses.txt', ndmin=2).reshape(-1, 3, 4)
    full = np.tile(np.eye(4), (len(poses), 1, 1))
    full[:, :3] = poses
    path, frusta = camera_path(full)
    # OpenCV cameras look along +Z with Y down; show the first camera's "up" (-Y) as up.
    o3d.visualization.draw([
        dict(name='TSDF mesh', geometry=mesh),
        dict(name='Fused surface points', geometry=cloud, is_visible=False),
        dict(name='Camera path', geometry=path),
        dict(name='Cameras', geometry=frusta)],
        title=f'3D map | {folder.parent.name}/{folder.name} (no ground truth; scale unverified)',
        bg_color=(1, 1, 1, 1), show_ui=True, point_size=3,
        eye=full[0][:3, 3] - 2.5 * full[0][:3, 2] - 1.5 * full[0][:3, 1],
        lookat=full[len(full) // 2][:3, 3] + 2 * full[0][:3, 2], up=-full[0][:3, 1])


if __name__ == '__main__':
    main()
