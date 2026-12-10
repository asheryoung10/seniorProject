"""Walk through the dense room cloud (dense_room.py) in Open3D.

    python3 experiments/room_v2/walk_room.py --dir results/scans/<name>              # starts at the camera of frame 110
    python3 experiments/room_v2/walk_room.py --dir results/scans/<name> --frame 400

In the window: open the side panel (Settings), Mouse controls -> Fly. Then W/S forward/back, A/D left/right,
Q/Z (or R/F) up/down, drag with the mouse to look around. Use the "Point size" slider if surfaces look gappy.
Only measured points are shown; places no camera measured stay empty. The wall surfaces from wall_layers.py are
extra layers, hidden at start (tick them in the side panel).
"""
import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, required=True, help='scan folder (with dense/room_points.ply and final/poses.txt)')
    p.add_argument('--frame', type=int, default=110, help='start at the camera of this recording frame')
    p.add_argument('--point-size', type=int, default=3)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    cloud = o3d.io.read_point_cloud(str(a.dir / 'dense/room_points.ply'))
    print(f'{len(cloud.points):,} measured points', flush=True)
    poses = np.loadtxt(a.dir / 'final/poses.txt', ndmin=2).reshape(-1, 3, 4)
    ids = np.loadtxt(a.dir / 'final/frame_ids.txt', dtype=int, ndmin=1)
    i = int(np.argmin(np.abs(ids - a.frame))); P = poses[i]
    eye, target, up = P[:, 3], P[:, 3] + P[:, 2], -P[:, 1]
    print(f'Start: camera of recording frame {ids[i]}', flush=True)
    if a.check:
        return
    geoms = [dict(name='Room (measured points)', geometry=cloud)]
    for name, f in (('Wall surface: measured (wall_layers.py)', 'walls_measured.ply'),
                    ('Wall surface: seen, plain (position estimated)', 'walls_seen_plain.ply')):
        if (a.dir / 'objects/layers' / f).is_file():           # optional, hidden: tick in the side panel
            m = o3d.io.read_triangle_mesh(str(a.dir / 'objects/layers' / f))
            if m.has_triangles():
                geoms.append(dict(name=name, geometry=m, is_visible=False))
    o3d.visualization.draw(geoms, title='Room walk-through (Fly mode: W/A/S/D)',
                           lookat=target, eye=eye, up=up, field_of_view=70, show_ui=True, bg_color=(.06, .07, .08, 1),
                           point_size=a.point_size, near_plane=.02)


if __name__ == '__main__':
    main()
