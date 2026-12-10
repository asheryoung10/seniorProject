"""Simple room picture: the room as a plain box (floor, walls, ceiling edges) and the furniture as measured shapes.
No labels, no object boxes.

    python3 experiments/room_v2/room_sketch.py --objects results/scans/<name>/objects          # writes room_sketch.png
    python3 experiments/room_v2/room_sketch.py --objects results/scans/<name>/objects --show   # also opens a 3D window

The box is ESTIMATED: a right-angle rectangle fitted around the measured walls, floor and furniture (the smallest
rectangle that holds 98% of them), from floor to ceiling height. Real walls that are not at right angles, or that
stand inside it, will not sit exactly on it. The furniture is the measured object points from room_objects.py
(nothing added), shaded by surface direction. Writes layers/room_box.ply (box edges, line set).
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def unit(v):
    return v / np.linalg.norm(v)


def fit_box(XY, trim=1.0):
    """Angle and extents of the smallest right-angle rectangle holding (100 - 2*trim)% of the points on each axis."""
    best = None
    for th in np.arange(-45, 45, .5):
        c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
        R = XY @ np.array([[c, -s], [s, c]])
        lo, hi = np.percentile(R, trim, 0), np.percentile(R, 100 - trim, 0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, th, lo, hi)
    return best[1:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--objects', type=Path, required=True, help='room_objects.py output folder')
    p.add_argument('--trim', type=float, default=1.0, help='percent of points left outside the box on each side')
    p.add_argument('--final', type=Path, help='final/ folder (default: the source named in objects.json)')
    p.add_argument('--show', action='store_true')
    a = p.parse_args()
    info = json.loads((a.objects / 'objects.json').read_text()); L = a.objects / 'layers'
    ax, ay, up = (np.array(info[k]) for k in ('floor_axis_x', 'floor_axis_y', 'up'))
    floor_h, room_h = info['floor_height'], info['room_height_m']

    def cloud(name):
        return o3d.io.read_point_cloud(str(L / f'{name}.ply'))
    ref = np.vstack([np.asarray(cloud(n).points) for n in ('walls', 'floor', 'objects')])
    th, lo, hi = fit_box(np.c_[ref @ ax, ref @ ay], a.trim)
    c, s = np.cos(np.radians(th)), np.sin(np.radians(th))
    bx, by = c * ax + s * ay, -s * ax + c * ay        # box axes in the world (rotated floor axes)
    base = floor_h * up
    corners = np.array([base + x * bx + y * by + z * up for z in (0, room_h) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    edges = [(0, 1), (2, 3), (0, 2), (1, 3), (4, 5), (6, 7), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    box = o3d.geometry.LineSet(o3d.utility.Vector3dVector(corners), o3d.utility.Vector2iVector(edges))
    box.paint_uniform_color((0, 0, 0)); o3d.io.write_line_set(str(L / 'room_box.ply'), box)
    size = hi - lo
    print(f'Box (estimated): {size[0]:.2f} x {size[1]:.2f} m, {room_h:.2f} m high, turned {th:+.1f} deg from the longest wall')

    obj = cloud('objects')                              # 2 cm object voxels; take the full-density measured points at them
    final = a.final or Path(info['source'])
    if not (final / 'measured_points.ply').is_file():
        final = a.objects.parent / 'final'
    full = o3d.io.read_point_cloud(str(final / 'measured_points.ply'))
    near = np.asarray(full.compute_point_cloud_distance(obj)) < .015
    obj = full.select_by_index(np.flatnonzero(near))
    obj.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.05, max_nn=30))
    print(f'Furniture: {len(obj.points):,} measured points')
    P = np.asarray(obj.points); N = np.asarray(obj.normals)
    centre = corners.mean(0); span = float(np.linalg.norm(hi - lo))
    light = unit(.5 * up + .3 * bx + .2 * by)

    views = []
    for k in range(4):                                  # look in from each side, from above, front wall left out
        fwd = [by, -bx, -by, bx][k]                     # viewing direction (horizontal part)
        side = np.cross(up, fwd)
        el = np.radians(28)
        z = unit(np.cos(el) * fwd - np.sin(el) * up); y = unit(-up + (up @ z) * z); x = np.cross(y, z)   # image x right, y down
        eye = centre - z * span * 1.15 + side * span * .15
        Wv, Hv, f = 900, 700, 620

        def proj(Q):
            Q = Q - eye; cz = Q @ z
            return Q @ x / cz * f + Wv / 2, Q @ y / cz * f + Hv / 2, cz
        img = np.full((Hv, Wv, 3), (238, 245, 247), np.uint8)       # paper colour (BGR)
        u, v, cz = proj(P)
        nrm = N * np.sign(((eye - P) * N).sum(1))[:, None]                   # face the camera
        shade = np.clip(.35 + .65 * np.abs(nrm @ light), 0, 1)
        g = (25 + 135 * shade).astype(np.uint8)
        order = np.argsort(-cz); u, v, g = u[order].astype(int), v[order].astype(int), g[order]
        for du in (0, 1):
            for dv in (0, 1):
                uu, vv = u + du, v + dv; ins = (uu >= 0) & (uu < Wv) & (vv >= 0) & (vv < Hv) & (cz[order] > .2)
                img[vv[ins], uu[ins]] = g[ins, None]
        U, V, _ = proj(corners)
        for i, j in edges:
            cv2.line(img, (int(U[i]), int(V[i])), (int(U[j]), int(V[j])), (20, 20, 20), 2, cv2.LINE_AA)
        views.append(img)
    out = cv2.vconcat([cv2.hconcat(views[:2]), cv2.hconcat(views[2:])])
    cv2.imwrite(str(a.objects / 'room_sketch.png'), out)
    print('wrote', a.objects / 'room_sketch.png')

    if a.show:
        obj.paint_uniform_color((.35, .35, .38))
        o3d.visualization.draw([dict(name='Furniture (measured)', geometry=obj),
                                dict(name='Room box (estimated)', geometry=box)],
                               title='Room', lookat=centre, eye=centre - unit(by - .8 * up) * span * 1.3, up=up,
                               show_ui=True, bg_color=(1, 1, 1, 1), point_size=3, line_width=3)


if __name__ == '__main__':
    main()
