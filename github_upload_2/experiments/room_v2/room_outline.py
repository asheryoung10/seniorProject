"""Manhattan room outline from a measured mesh (display and floor-plan layer; nothing here is new depth).

1. Up = measured floor normal (planes.json from fit_room_planes.py).
2. The dominant wall direction is the peak of the horizontal surface-normal angles modulo 90 deg.
3. Along each of the two wall axes, surface area facing that axis is histogrammed by position. For each
   side of the room, the outermost position holding at least --min-wall-area of inward-facing surface
   is the wall.
4. Outputs (in --output):
     walls_supported.ply   wall cells (8 cm) that contain measured surface within 6 cm of the wall
     walls_gap_filled.ply  holes narrower than --max-gap inside supported wall areas (not measured)
     room_outline.ply      line set: wall/floor and wall/ceiling edges of the rectangle (inferred)
     outline.json          wall positions, measured support, room size, ceiling height
     plan.png, dollhouse.png  figures with semantic tints (floor tan, walls blue, ceiling hidden, rest photo)
"""
import argparse, json
import cv2, numpy as np
from common import *
from fit_room_planes import cells_to_mesh


def histogram_peak(values, weights, lo, hi, step):
    h, e = np.histogram(values, bins=np.arange(lo, hi + step, step), weights=weights)
    return h, (e[:-1] + e[1:]) / 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--surface-dir', required=True, type=Path); p.add_argument('--planes', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path); p.add_argument('--min-wall-area', type=float, default=.35)
    p.add_argument('--cell', type=float, default=.08); p.add_argument('--max-gap', type=float, default=.40)
    p.add_argument('--gain', type=float, default=1.6)
    a = p.parse_args()
    info = json.loads((a.planes / 'planes.json').read_text()); up = np.array(info['floor_normal_up']); fd = info['floor_d']
    ceiling = [r for r in info['planes'] if r['kind'] == 'ceiling' and r['status'] == 'modelled']
    mesh = o3d.io.read_triangle_mesh(str(a.surface_dir / 'mesh.ply')); mesh.compute_triangle_normals()
    o3d.utility.random.seed(0); count = 600000; area_pp = mesh.get_surface_area() / count
    s = mesh.sample_points_uniformly(count, use_triangle_normal=True); P, N, C = np.asarray(s.points), np.asarray(s.normals), np.asarray(s.colors)
    height = P @ up + fd
    a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
    vert = np.abs(N @ up) < .2
    ang = np.degrees(np.arctan2(N[vert] @ a2, N[vert] @ a1)) % 90
    h, c = histogram_peak(ang, None, 0, 90, 1.)
    h = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(5) / 5, 'same')[3:-3]; theta = float(c[np.argmax(h)])
    ex = np.cos(np.radians(theta)) * a1 + np.sin(np.radians(theta)) * a2; ey = np.cross(up, ex)
    centre = np.median(np.array([q[:3, 3] for q in load_surface(a.surface_dir).values()]), 0)
    walls, report = {}, dict(theta_deg=theta, walls={})
    for axis_name, axis in (('x', ex), ('y', ey)):
        coord = (P - centre) @ axis; facing = N @ axis
        for side, sign in (('min', 1), ('max', -1)):  # wall at min coordinate faces +axis (into the room)
            sel = vert & (sign * facing > np.cos(np.radians(20))) & (height > .15)
            hh, cc = histogram_peak(coord[sel], np.full(sel.sum(), area_pp), -6, 6, .04)
            strong = np.flatnonzero(hh >= a.min_wall_area * .25)  # 4 cm bins; wall = area over ~3 neighbouring bins
            score = np.convolve(hh, np.ones(3), 'same')
            cand = [i for i in range(len(cc)) if score[i] >= a.min_wall_area and (cc[i] < 0 if side == 'min' else cc[i] > 0)]
            if not cand:
                report['walls'][f'{axis_name}{side}'] = dict(found=False); continue
            i = min(cand) if side == 'min' else max(cand)
            j = max(range(max(i - 2, 0), min(i + 3, len(cc))), key=lambda k: score[k])  # refine to the local maximum
            pos = float(cc[j]); walls[f'{axis_name}{side}'] = (axis, sign, pos)
            report['walls'][f'{axis_name}{side}'] = dict(found=True, position_m=pos, supporting_area_m2=float(score[j]))
    report['room_size_m'] = {ax: (walls[f'{ax}max'][2] - walls[f'{ax}min'][2]) if f'{ax}min' in walls and f'{ax}max' in walls else None for ax in 'xy'}
    top = float(np.median([ -r['d'] if False else 0 for r in ceiling])) if False else None
    ceil_h = float(ceiling[0]['height_above_floor_m']) if ceiling else 2.4
    report['ceiling_height_m'] = ceil_h if ceiling else None
    # wall layers: cells with measured surface near each wall plane
    sup, gap = o3d.geometry.TriangleMesh(), o3d.geometry.TriangleMesh()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(a.max_gap / 2 / a.cell)) + 1,) * 2)
    for key, (axis, sign, pos) in walls.items():
        other = ey if axis is ex else ex
        near = vert & (np.abs((P - centre) @ axis - pos) < .06) & (np.abs(N @ axis) > .8)
        u, v = (P[near] - centre) @ other, height[near]
        if len(u) < 50: continue
        lo_u = u.min() - 2 * a.cell; shape = (int((ceil_h + .1) / a.cell) + 2, int((u.max() - lo_u) / a.cell) + 3)
        ij = np.c_[np.floor((u - lo_u) / a.cell), np.floor(v / a.cell)].astype(int); ok = (ij[:, 1] >= 0) & (ij[:, 1] < shape[0])
        hits = np.zeros(shape); np.add.at(hits, (ij[ok, 1], ij[ok, 0]), 1)
        cols = np.zeros((*shape, 3)); np.add.at(cols, (ij[ok, 1], ij[ok, 0]), C[near][ok])
        have = (hits >= .25 * a.cell ** 2 / area_pp).astype(np.uint8)
        closed = cv2.morphologyEx(have, cv2.MORPH_CLOSE, kernel); g = (closed == 1) & (have == 0)
        colour = np.clip(cols / np.maximum(hits[..., None], 1), 0, 1) * .6 + .4 * np.array([.55, .7, .95])
        origin = centre + pos * axis - fd * up - (centre @ up) * up + lo_u * other
        origin = centre + pos * axis + (lo_u) * other; origin = origin - (origin @ up + fd) * up  # on the floor
        sup += cells_to_mesh(have == 1, colour, origin, other, up, a.cell)
        gap += cells_to_mesh(g, np.broadcast_to(np.array([.85, .25, .12]), colour.shape), origin, other, up, a.cell)
        report['walls'][key].update(supported_area_m2=float(have.sum() * a.cell ** 2), gap_filled_area_m2=float(g.sum() * a.cell ** 2),
                                    measured_length_m=float(np.ptp(u)))
    a.output.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(a.output / 'walls_supported.ply'), sup); o3d.io.write_triangle_mesh(str(a.output / 'walls_gap_filled.ply'), gap)
    if all(k in walls for k in ('xmin', 'xmax', 'ymin', 'ymax')):
        xs, ys = (walls['xmin'][2], walls['xmax'][2]), (walls['ymin'][2], walls['ymax'][2])
        corners = [centre + x * ex + y * ey for x, y in ((xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1]))]
        floor_pts = [c - (c @ up + fd) * up for c in corners]; ceil_pts = [f + ceil_h * up for f in floor_pts]
        pts = np.array(floor_pts + ceil_pts); lines = [[i, (i + 1) % 4] for i in range(4)] + [[4 + i, 4 + (i + 1) % 4] for i in range(4)] + [[i, i + 4] for i in range(4)]
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts), o3d.utility.Vector2iVector(lines)); ls.paint_uniform_color([.95, .8, .2])
        o3d.io.write_line_set(str(a.output / 'room_outline.ply'), ls); report['outline_corners_floor'] = np.array(floor_pts).tolist()
    report.update(up=up.tolist(), floor_d=fd, axes=dict(x=ex.tolist(), y=ey.tolist()), centre=centre.tolist(),
                  note='Wall positions are the outermost inward-facing surfaces with enough area; outline lines are inferred, not measured.')
    (a.output / 'outline.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k in ('theta_deg', 'walls', 'room_size_m', 'ceiling_height_m')}, indent=1))

    # ---- figures: semantic tint, ceiling removed ----
    m = o3d.geometry.TriangleMesh(mesh); tri = np.asarray(m.triangles); V = np.asarray(m.vertices)
    th = V[tri].mean(1) @ up + fd; m.remove_triangles_by_mask(th > min(ceil_h - .45, 2.0)); m.remove_unreferenced_vertices()
    V = np.asarray(m.vertices); m.compute_vertex_normals(); vn = np.asarray(m.vertex_normals); vc = np.asarray(m.vertex_colors).copy()
    vh = V @ up + fd; is_floor = (np.abs(vn @ up) > .85) & (vh < .12)
    vc = np.clip(vc * a.gain, 0, 1); vc[is_floor] = .45 * vc[is_floor] + .55 * np.array([.85, .66, .42])
    m.vertex_colors = o3d.utility.Vector3dVector(vc)
    sup_cut = o3d.geometry.TriangleMesh(sup); st = np.asarray(sup_cut.vertices)[np.asarray(sup_cut.triangles)].mean(1) @ up + fd
    sup_cut.remove_triangles_by_mask(st > min(ceil_h - .45, 2.0)); gap_cut = o3d.geometry.TriangleMesh(gap)
    gt = np.asarray(gap_cut.vertices)[np.asarray(gap_cut.triangles)].mean(1) @ up + fd if gap.has_triangles() else np.zeros(0)
    if gap.has_triangles(): gap_cut.remove_triangles_by_mask(gt > min(ceil_h - .45, 2.0))
    def render_set(geoms, title):
        both = o3d.geometry.TriangleMesh()
        for g_ in geoms: both += g_
        view = MeshView(both, 1.0)
        S = 640; xy = np.c_[(V - centre) @ ex, (V - centre) @ ey]; r = float(np.percentile(np.abs(xy), 97, axis=0).max()) + .3
        k = np.array([[1.0 * S, 0, S / 2], [0, 1.0 * S, S / 2], [0, 0, 1]]); tiles = []
        base = centre - (centre @ up + fd) * up
        for ang in (30, 120, 210, 300):
            d = np.cos(np.radians(ang)) * ex + np.sin(np.radians(ang)) * ey; eye = base + 2.0 * r * d + 2.4 * r * up
            z = base + .3 * up - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
            pose = np.eye(4); pose[:3, :3] = np.c_[x, y, z]; pose[:3, 3] = eye
            tiles.append(label(view.render(k, pose, (S, S))[0], f'{title}: oblique {ang} deg'))
        span = 2 * r; g_ = (np.arange(S) + .5) / S - .5; gx, gy = np.meshgrid(g_ * span, -g_ * span)
        origins = base + 3 * up + gx[..., None] * ex + gy[..., None] * ey
        rays = np.concatenate([origins, np.broadcast_to(-up, origins.shape)], -1).astype(np.float32)
        hit = view.scene.cast_rays(o3d.core.Tensor(rays)); t = hit['t_hit'].numpy(); ok = np.isfinite(t)
        prim = np.where(ok, hit['primitive_ids'].numpy(), 0).astype(np.int64); tr = view.tri[prim]; uv = hit['primitive_uvs'].numpy()
        col = view.col[tr[..., 0]] * (1 - uv[..., :1] - uv[..., 1:]) + view.col[tr[..., 1]] * uv[..., :1] + view.col[tr[..., 2]] * uv[..., 1:]
        plan = (255 * np.clip(col, 0, 1)).astype(np.uint8)[..., ::-1].copy(); plan[~ok] = (26, 18, 14)
        if 'outline_corners_floor' in report:
            cs = np.array(report['outline_corners_floor']); px = np.c_[((cs - base) @ ex / span + .5) * S, (.5 - (cs - base) @ ey / span) * S].astype(int)
            cv2.polylines(plan, [px.reshape(-1, 1, 2)], True, (40, 200, 245), 2, cv2.LINE_AA)
            sx, sy = report['room_size_m']['x'], report['room_size_m']['y']
            cv2.putText(plan, f'outline {sx:.2f} x {sy:.2f} m, ceiling {ceil_h:.2f} m', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 200, 245), 1, cv2.LINE_AA)
        bar = int(S / span); cv2.line(plan, (12, S - 14), (12 + bar, S - 14), (255, 255, 255), 2)
        cv2.putText(plan, '1 m', (16, S - 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        return tiles, label(plan, f'{title}: plan, yellow = inferred outline')
    tiles, plan = render_set([m], 'measured')
    cv2.imwrite(str(a.output / 'dollhouse_measured.png'), cv2.vconcat([cv2.hconcat(tiles[:2] + [plan]), cv2.hconcat(tiles[2:] + [np.full_like(plan, 20)])]))
    tiles2, plan2 = render_set([m, sup_cut, gap_cut], 'measured + wall layer')
    cv2.imwrite(str(a.output / 'dollhouse_structured.png'), cv2.vconcat([cv2.hconcat(tiles2[:2] + [plan2]), cv2.hconcat(tiles2[2:] + [np.full_like(plan2, 20)])]))


if __name__ == '__main__':
    main()
