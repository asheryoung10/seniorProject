"""Open the room_objects.py result in 3D: floor, walls, ceiling and each object as separate layers, with labels.

    python3 experiments/room_v2/view_objects.py --dir results/scans/<name>/objects
    python3 experiments/room_v2/view_objects.py --dir results/scans/<name>/objects --check     # no window, print what loads

Layers (tick boxes in the side panel): Objects (one colour per object), Object boxes, Floor (tan),
Wall surface: measured (grey, from wall_layers.py), Wall surface: seen, plain (blue-grey: the cameras looked at it but
stereo found no depth, so its POSITION comes from the wall plane; brightness is from the photos), Wall points (hidden),
Ceiling (pale yellow, hidden by default so you can look in from above), Other measured points (hidden).
Labels "#id guess" float above each object. Mouse: left-drag rotates, right-drag or Ctrl+left-drag pans, wheel zooms.
"""
import argparse, json
from pathlib import Path

import numpy as np
import open3d as o3d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, required=True); p.add_argument('--check', action='store_true')
    a = p.parse_args()
    info = json.loads((a.dir / 'objects.json').read_text()); L = a.dir / 'layers'
    layers = [('Objects', 'objects.ply', True), ('Floor', 'floor.ply', True), ('Wall points', 'walls.ply', False),
              ('Ceiling', 'ceiling.ply', False), ('Other measured points', 'unassigned.ply', False)]
    geoms = []
    for name, f, vis in layers:
        g = o3d.io.read_point_cloud(str(L / f))
        print(f'{name}: {len(g.points):,} points', flush=True)
        if len(g.points):
            geoms.append(dict(name=name, geometry=g, is_visible=vis))
    for name, f, vis in (('Wall surface: measured', 'walls_measured.ply', True),
                         ('Wall surface: seen, plain (position estimated)', 'walls_seen_plain.ply', True)):
        if (L / f).is_file():
            m = o3d.io.read_triangle_mesh(str(L / f))
            if m.has_triangles():
                m.compute_vertex_normals(); geoms.append(dict(name=name, geometry=m, is_visible=vis))
                print(f'{name}: {m.get_surface_area():.1f} m^2', flush=True)
    boxes = o3d.io.read_line_set(str(L / 'object_boxes.ply'))
    if len(boxes.lines):
        geoms.append(dict(name='Object boxes', geometry=boxes, is_visible=True))
    up = np.array(info['up'])
    labels = [(np.array(o['box_corners_3d']).mean(0) + up * (o['top_m'] - o['bottom_m']) / 2 + up * .1,
               f"#{o['id']} {o['guess'].split(' (')[0]}") for o in info['objects']]
    for _, t in labels:
        print('  ' + t)
    if a.check:
        return
    pts = np.vstack([np.asarray(g['geometry'].points) for g in geoms if isinstance(g['geometry'], o3d.geometry.PointCloud) and g['is_visible']])
    target = np.median(pts, 0); span = float(np.linalg.norm(np.ptp(np.percentile(pts, [5, 95], 0), 0)))
    side = np.array(info['floor_axis_y'])
    eye = target - .6 * span * side + .9 * span * up

    def init(vis):
        for pos, text in labels:
            vis.add_3d_label(pos, text)
    o3d.visualization.draw(geoms, title='Room objects (size-based labels; check object_photos.png)', lookat=target, eye=eye, up=up,
                           show_ui=True, bg_color=(.10, .12, .14, 1), point_size=3, line_width=3, on_init=init)


if __name__ == '__main__':
    main()
