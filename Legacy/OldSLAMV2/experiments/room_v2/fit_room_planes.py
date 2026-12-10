"""Detect well-observed floor / vertical planes in a fused mesh and write them as SEPARATE layers.

    planes_supported.ply   flat cells that contain measured surface (coloured from the measurements)
    planes_gap_filled.ply  flat cells with no measurement, added only where a hole inside a supported
                           plane is narrower than --max-gap (tinted so it cannot be mistaken for data)
    measured_remainder.ply the measured mesh without the triangles the planes replace
    room_structured.ply    remainder + both plane layers, for one-file viewing
    planes.json            plane equations, areas, flatness and angles

Nothing is extended beyond the measured footprint: open doors, occluded areas and unseen backs stay empty.
"""
import argparse, json
import cv2, numpy as np
from common import *

TINT = {'floor': (.80, .62, .40), 'vertical': (.45, .62, .85), 'ceiling': (.75, .75, .62)}


def gravity_from_normals(mesh, guess, max_angle_deg=35):
    """Direction that the most horizontal surface area faces (floor, ceiling, table tops), searched within
    max_angle_deg of the mean camera up. Area-weighted mean shift on triangle normals."""
    mesh.compute_triangle_normals()
    v = np.asarray(mesh.vertices); t = np.asarray(mesh.triangles); n = np.asarray(mesh.triangle_normals)
    w = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1) / 2
    n = n * np.sign(n @ guess)[:, None]  # fold floor and ceiling normals together
    keep = n @ guess > np.cos(np.radians(max_angle_deg)); n, w = n[keep], w[keep]
    up = guess.copy()
    for radius in (20, 12, 6, 3):
        for _ in range(20):
            near = n @ up > np.cos(np.radians(radius))
            if not near.any(): break
            new = (n[near] * w[near, None]).sum(0); new /= np.linalg.norm(new)
            if np.degrees(np.arccos(min(1, new @ up))) < .01: up = new; break
            up = new
    return up


def detect(points, up, tol, min_area, area_per_point, rounds=10):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)); index = np.arange(len(points)); found = []
    o3d.utility.random.seed(0)
    for _ in range(rounds):
        if len(index) < 2000: break
        model, inl = cloud.segment_plane(tol, 3, 3000)
        inl = np.asarray(inl); n = np.asarray(model[:3]); d = model[3] / np.linalg.norm(n); n = n / np.linalg.norm(n)
        if len(inl) * area_per_point < min_area: break
        tilt = float(np.degrees(np.arccos(min(1, abs(n @ up)))))
        kind = 'floor' if tilt < 12 else 'vertical' if tilt > 82 else 'other'
        found.append(dict(normal=n, d=float(d), kind=kind, tilt_from_up_deg=tilt, points=index[inl]))
        keep = np.ones(len(index), bool); keep[inl] = False
        cloud = cloud.select_by_index(np.flatnonzero(keep)); index = index[keep]
    return found


def cells_to_mesh(mask, colours, origin, e1, e2, cell):
    ys, xs = np.nonzero(mask); verts, tris, cols = [], [], []
    for k, (y, x) in enumerate(zip(ys, xs)):
        base = origin + x * cell * e1 + y * cell * e2
        verts += [base, base + cell * e1, base + cell * e1 + cell * e2, base + cell * e2]
        tris += [[4 * k, 4 * k + 1, 4 * k + 2], [4 * k, 4 * k + 2, 4 * k + 3], [4 * k, 4 * k + 2, 4 * k + 1], [4 * k, 4 * k + 3, 4 * k + 2]]
        cols += [colours[y, x]] * 4
    mesh = o3d.geometry.TriangleMesh()
    if verts:
        mesh.vertices = o3d.utility.Vector3dVector(np.array(verts)); mesh.triangles = o3d.utility.Vector3iVector(np.array(tris))
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.array(cols), 0, 1)); mesh.compute_vertex_normals()
    return mesh


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--surface-dir', required=True, type=Path); p.add_argument('--output', required=True, type=Path)
    p.add_argument('--tolerance', type=float, default=.05, help='Plane inlier distance (m)')
    p.add_argument('--min-area', type=float, default=2.0, help='Measured area a plane needs to be accepted (m^2)')
    p.add_argument('--cell', type=float, default=.08); p.add_argument('--max-gap', type=float, default=.40)
    p.add_argument('--cutaway-height', type=float, default=0, help='Also write measured_cutaway.ply without surfaces this high above the floor (display copy)')
    p.add_argument('--min-island', type=float, default=.25, help='Drop supported patches smaller than this (m^2)')
    a = p.parse_args()
    mesh = o3d.io.read_triangle_mesh(str(a.surface_dir / 'mesh.ply')); mesh.compute_vertex_normals()
    poses = load_surface(a.surface_dir)
    cam_up = -np.mean([q[:3, 1] for q in poses.values()], axis=0); cam_up /= np.linalg.norm(cam_up)
    up = gravity_from_normals(mesh, cam_up)
    area = mesh.get_surface_area(); count = 500000
    o3d.utility.random.seed(0)
    sample = mesh.sample_points_uniformly(count, use_triangle_normal=True)
    pts = np.asarray(sample.points); col = np.asarray(sample.colors); nrm = np.asarray(sample.normals)
    # Detect horizontal and vertical planes separately, each only among surface that faces that way, so RANSAC
    # cannot return slanted slabs that cut through clutter (inliers whose own normals disagree with the plane).
    planes = []
    for keep in (np.abs(nrm @ up) > np.cos(np.radians(15)), np.abs(nrm @ up) < np.sin(np.radians(15))):
        sub = np.flatnonzero(keep)
        for q in detect(pts[sub], up, a.tolerance, a.min_area, area / count):
            q['points'] = sub[q['points']]; planes.append(q)
    planes.sort(key=lambda q: -len(q['points']))
    camera_height = float(np.median([q[:3, 3] @ up for q in poses.values()]))
    horizontal = [q for q in planes if q['kind'] == 'floor']
    for q in horizontal: q['height'] = float(-q['d'] / (q['normal'] @ up))
    below = [q for q in horizontal if q['height'] < camera_height - .5]
    floor = min(below, key=lambda q: q['height']) if below else None
    above = [q for q in horizontal if q['height'] > camera_height + .3]
    ceiling_ref = max(above, key=lambda q: len(q['points'])) if above else None
    # gravity from the larger of floor and ceiling (a small floor patch can be tilted by layering)
    ref = max([q for q in (floor, ceiling_ref) if q is not None], key=lambda q: len(q['points']), default=None)
    if ref is not None:
        up = ref['normal'] * np.sign(ref['normal'] @ up)
    for q in planes:
        q['tilt_from_up_deg'] = float(np.degrees(np.arccos(min(1, abs(q['normal'] @ up)))))
        q['kind'] = 'horizontal' if q['tilt_from_up_deg'] < 12 else 'vertical' if q['tilt_from_up_deg'] > 82 else 'other'
        if q['kind'] != 'horizontal': continue
        q['height'] = float(-q['d'] / (q['normal'] @ up))
        if q is floor: q['kind'] = 'floor'
        elif floor is not None:
            q['height_above_floor'] = q['height'] - floor['height']
            if q['height_above_floor'] > 2.0: q['kind'] = 'ceiling'
        elif q['height'] > camera_height + .3:
            q['kind'] = 'ceiling'; q['height_above_floor'] = None
    centres = np.array([q[:3, 3] for q in poses.values()])
    supported, gaps, report = o3d.geometry.TriangleMesh(), o3d.geometry.TriangleMesh(), []
    tri_centre = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].mean(axis=1); replace = np.zeros(len(tri_centre), bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(a.max_gap / 2 / a.cell)) + 1,) * 2)
    for number, q in enumerate(planes):
        n, d = q['normal'], q['d']
        if n @ centres.mean(0) + d < 0: n, d = -n, -d  # normal towards the cameras
        P = pts[q['points']]; C = col[q['points']]
        signed = P @ n + d
        entry = dict(plane=number, kind=q['kind'], normal=n.tolist(), d=d, tilt_from_up_deg=q['tilt_from_up_deg'],
                     measured_area_m2=float(len(P) * area / count), rms_distance_m=float(np.sqrt(np.mean(signed ** 2))))
        centroid = P.mean(0)
        if q['kind'] == 'other':
            report.append(dict(entry, status='not modelled (neither floor nor vertical)')); continue
        if q['kind'] == 'horizontal':
            report.append(dict(entry, height_above_floor_m=q.get('height_above_floor'),
                               status='not modelled (horizontal surface above the floor, e.g. table top, bed or seat)')); continue
        if q['kind'] == 'ceiling':
            entry['height_above_floor_m'] = q['height_above_floor']
        twin = next((r for r in report if r['status'] == 'modelled' and r['kind'] == q['kind'] and q['kind'] != 'ceiling'
                     and np.degrees(np.arccos(min(1, abs(np.dot(r['normal'], n))))) < 25
                     and abs(centroid @ np.array(r['normal']) + r['d']) < .40), None)
        if twin is not None:
            report.append(dict(entry, status=f"not modelled (second layer of plane {twin['plane']})",
                               angle_to_first_layer_deg=float(np.degrees(np.arccos(min(1, abs(np.dot(twin['normal'], n)))))),
                               offset_from_first_layer_m=float(centroid @ np.array(twin['normal']) + twin['d']))); continue
        e2 = up - (up @ n) * n if q['kind'] == 'vertical' else np.cross(n, [1., 0, 0])
        e2 /= np.linalg.norm(e2); e1 = np.cross(e2, n)
        uv = np.c_[P @ e1, P @ e2]; lo = uv.min(0) - 3 * a.cell
        ij = np.floor((uv - lo) / a.cell).astype(int); shape = (ij[:, 1].max() + 4, ij[:, 0].max() + 4)
        hits = np.zeros(shape); np.add.at(hits, (ij[:, 1], ij[:, 0]), 1)
        sums = np.zeros((*shape, 3)); np.add.at(sums, (ij[:, 1], ij[:, 0]), C)
        full = count / area * a.cell ** 2  # samples a fully covered cell would hold
        have = (hits >= .25 * full).astype(np.uint8)
        labels_n, lab, stats, _ = cv2.connectedComponentsWithStats(have, connectivity=8)
        for k in range(1, labels_n):
            if stats[k, cv2.CC_STAT_AREA] * a.cell ** 2 < a.min_island: have[lab == k] = 0
        closed = cv2.morphologyEx(have, cv2.MORPH_CLOSE, kernel)
        gap = (closed == 1) & (have == 0)
        colour = np.where(hits[..., None] > 0, sums / np.maximum(hits[..., None], 1), 0)
        colour = np.clip(colour, 0, 1) * .7 + .3 * np.array(TINT[q['kind']]) * np.clip(colour.mean(-1, keepdims=True) * 2.2 + .15, 0, 1)
        origin = -d * n + lo[0] * e1 + lo[1] * e2
        supported += cells_to_mesh(have == 1, colour, origin, e1, e2, a.cell)
        gaps += cells_to_mesh(gap, np.broadcast_to(np.array([.85, .25, .12]), colour.shape), origin, e1, e2, a.cell)
        # measured triangles that lie on this plane inside the modelled footprint are replaced in the structured view
        dist = tri_centre @ n + d; tuv = np.floor((np.c_[tri_centre @ e1, tri_centre @ e2] - lo) / a.cell).astype(int)
        inside = (tuv[:, 0] >= 0) & (tuv[:, 0] < shape[1]) & (tuv[:, 1] >= 0) & (tuv[:, 1] < shape[0])
        on = np.zeros(len(tri_centre), bool); on[inside] = closed[tuv[inside, 1], tuv[inside, 0]] == 1
        replace |= on & (np.abs(dist) <= 1.5 * a.tolerance)
        entry.update(status='modelled', supported_area_m2=float(have.sum() * a.cell ** 2), gap_filled_area_m2=float(gap.sum() * a.cell ** 2),
                     extent_m=[float(v) for v in (uv.max(0) - uv.min(0))])
        report.append(entry)
    modelled = [r for r in report if r['status'] == 'modelled']
    angles = [dict(planes=[r1['plane'], r2['plane']], kinds=[r1['kind'], r2['kind']],
                   angle_deg=float(np.degrees(np.arccos(min(1, abs(np.dot(r1['normal'], r2['normal'])))))))
              for i, r1 in enumerate(modelled) for r2 in modelled[i + 1:]]
    a.output.mkdir(parents=True, exist_ok=True)
    rest = o3d.geometry.TriangleMesh(mesh); rest.remove_triangles_by_mask(replace); rest.remove_unreferenced_vertices(); rest.compute_vertex_normals()
    a.output.mkdir(parents=True, exist_ok=True)
    floor_rows = [r for r in report if r['kind'] == 'floor' and r['status'] == 'modelled']
    floor_reference = None
    if floor_rows:
        fn, fd = np.array(floor_rows[0]['normal']), floor_rows[0]['d']
        fn, fd = (fn, fd) if fn @ up > 0 else (-fn, -fd); floor_reference = 'floor plane'
    elif a.cutaway_height:
        # no floor plane: use the lowest upward-facing measured surface (2nd percentile) for the display cut only
        upward = np.abs(nrm @ up) > np.cos(np.radians(15)); low = pts[upward] @ up
        low = low[low < camera_height - .5]
        if len(low):
            fn, fd = up, -float(np.percentile(low, 2)); floor_reference = 'lowest upward-facing surface (2nd percentile); no floor plane'
    if floor_reference and a.cutaway_height:
        cut = o3d.geometry.TriangleMesh(mesh); hgt = np.asarray(cut.vertices)[np.asarray(cut.triangles)].mean(1) @ fn + fd
        cut.remove_triangles_by_mask(hgt > a.cutaway_height); cut.remove_unreferenced_vertices(); cut.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(a.output / 'measured_cutaway.ply'), cut)
        summary_extra = dict(cutaway_height_m=a.cutaway_height, floor_normal_up=fn.tolist(), floor_d=fd, floor_reference=floor_reference)
    else:
        summary_extra = {}
    for name, m in [('planes_supported.ply', supported), ('planes_gap_filled.ply', gaps), ('measured_remainder.ply', rest),
                    ('room_structured.ply', rest + supported + gaps)]:
        o3d.io.write_triangle_mesh(str(a.output / name), m)
    for name in ('poses.txt', 'frame_ids.txt'):
        (a.output / name).write_text((a.surface_dir / name).read_text())
    summary = dict(source_mesh=str(a.surface_dir / 'mesh.ply'), up=up.tolist(), tolerance_m=a.tolerance, cell_m=a.cell, max_gap_m=a.max_gap,
                   planes=report, angles_between_modelled_planes=angles, **summary_extra,
                   note='Plane layers are an approximation of measured surface. supported = cells containing measurements; gap_filled = '
                        'holes narrower than max_gap inside a supported plane. Nothing else is filled.')
    (a.output / 'planes.json').write_text(json.dumps(summary, indent=2) + '\n')
    for r in report:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('normal',)})
    for x in angles: print(x)


if __name__ == '__main__':
    main()
