"""Where is what: split a room scan into floor, ceiling, walls and separate objects, then label the objects.

    python3 experiments/room_v2/room_objects.py --dir results/scans/<name>/final [--output results/scans/<name>/objects]

The cameras are monochrome and no trained detector is used, so objects are found from 3D shape only:
  1. "up" from the normals of horizontal surfaces (started from the cameras' average up direction);
  2. floor = lowest large up-facing layer, ceiling = highest large down-facing layer;
  3. walls = large vertical planes (RANSAC) that span most of the floor-to-ceiling height;
  4. everything else between floor and ceiling is clustered (DBSCAN); each cluster is one object;
  5. each object gets a size-based guess (bed, desk/table, tall furniture, chair-sized, low object ...).
The guess is a hint from size and height only; the photo of each object (object_photos.png) is what
confirms it. Objects that touch (a chair pushed under a desk) come out as one object.

Output (in --output):
  objects.json          floor/ceiling height, walls, and per object: guess, size, height, position, best photo frame
  floor_plan.png        top view with walls, object footprints, labels and the camera path (1 m grid)
  object_photos.png     for each object, the recording frame that shows it best, with its 3D box drawn in
  objects_view.png      3D overview render
  layers/*.ply          floor, ceiling, walls, objects (coloured per object), object boxes (line set)
Open in 3D with labels:  python3 experiments/room_v2/view_objects.py --dir <output>
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180], [70, 240, 240],
                    [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [220, 190, 255], [170, 110, 40], [255, 250, 200],
                    [128, 0, 0], [170, 255, 195], [128, 128, 0], [255, 215, 180], [0, 0, 128], [128, 128, 128]]) / 255.


def unit(v):
    return v / np.linalg.norm(v)


def find_up(N, up0, iters=4):
    up = unit(up0)
    for tol in (35, 20, 10, 6)[:iters]:
        s = N @ up; sel = np.abs(s) > np.cos(np.radians(tol))
        if sel.sum() < 100:
            break
        up = unit((N[sel] * np.sign(s[sel])[:, None]).mean(0))
    return up


def layer_height(h, lowest=True, min_frac=.04, bin_m=.02):
    """Lowest (or highest) height bin group that holds at least min_frac of the given points."""
    if len(h) < 50:
        return None
    bins = np.arange(h.min() - bin_m, h.max() + 2 * bin_m, bin_m); cnt, _ = np.histogram(h, bins)
    cnt = np.convolve(cnt, [1, 1, 1], 'same')
    order = range(len(cnt)) if lowest else range(len(cnt) - 1, -1, -1)
    thr = min_frac * len(h)
    for i in order:
        if cnt[i] >= thr:
            j = i  # climb to the local peak
            step = 1 if lowest else -1
            while 0 <= j + step < len(cnt) and cnt[j + step] > cnt[j]:
                j += step
            return float(bins[j] + bin_m / 2)
    return None


def local_layer(XY, h, sel, global_h, lowest, cell=.4, window=.12, min_pts=12):
    """Height of a horizontal layer per floor cell (handles a slightly bent map); empty cells take neighbours' values."""
    lo = XY.min(0); ij = np.floor((XY - lo) / cell).astype(int); n = ij.max(0) + 1
    grid = np.full(n, np.nan)
    use = sel & (np.abs(h - global_h) < window)
    order = np.argsort(h[use] if lowest else -h[use]); cells = ij[use][order]; hs = h[use][order]
    key = cells[:, 0] * n[1] + cells[:, 1]
    for k in np.unique(key):
        v = hs[key == k]
        if len(v) >= min_pts:
            grid.flat[k] = np.median(v[:max(min_pts, len(v) // 3)])  # lowest (or highest) third of that layer
    for _ in range(60):  # fill holes from neighbours, then fall back to the global height
        miss = np.isnan(grid)
        if not miss.any():
            break
        pad = np.pad(grid, 1, constant_values=np.nan)
        nb = np.stack([pad[1 + dx:1 + dx + n[0], 1 + dy:1 + dy + n[1]] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy])
        with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
            __import__('warnings').simplefilter('ignore'); fill = np.nanmedian(nb, 0)
        grid[miss] = fill[miss]
    grid[np.isnan(grid)] = global_h
    return grid[ij[:, 0], ij[:, 1]]


def guess(o):
    """Name from size and height only (typical furniture sizes). A hint, not a recognition result."""
    L, W, top, low, surf, surf_area = o['length_m'], o['width_m'], o['top_m'], o['bottom_m'], o['main_top_surface_m'], o['main_top_surface_area_m2']
    fp = L * W
    if 1.6 <= L <= 2.3 and .7 <= W <= 1.7 and low < .2 and top < 1.0:
        return 'bed / mattress'
    if top >= 1.4 and top - low >= 1.2 and W <= .7:
        return 'tall furniture (shelf, wardrobe, hanging clothes)'
    if (surf is not None and .6 <= surf <= .95 and surf_area >= .2 or o.get('desk_height_surface_area_m2', 0) >= .1 and L >= .9) and L >= .7:
        return 'desk / table' + (' with things on it' if top > .95 + .3 else '')
    if low > .35:
        return 'item above the floor (on furniture or hanging)'
    if .65 <= top < 1.35 and L <= .9 and fp <= .7:
        return 'chair-sized object'
    if top < .6 and fp <= .9:
        return 'low object (bag, box, shoes, cushion)'
    if top < .9 and fp > .9:
        return 'low furniture'
    return 'object'



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, required=True, help='final/ folder with measured_points.ply, poses.txt, frame_ids.txt')
    p.add_argument('--output', type=Path)
    p.add_argument('--voxel', type=float, default=.02)
    p.add_argument('--eps', type=float, default=.06, help='DBSCAN neighbour distance (m)')
    p.add_argument('--min-points', type=int, default=200, help='smallest object kept (points after voxel down-sampling)')
    p.add_argument('--wall-min-span', type=float, default=.5, help='a wall spans at least this fraction of floor-to-ceiling height')
    p.add_argument('--split-area', type=float, default=1.2, help='clusters with a larger footprint (m^2) are re-split with a finer distance')
    p.add_argument('--floor-band', type=float, default=.12, help='points this close above the floor count as floor (depth noise on carpet)')
    p.add_argument('--ceiling-band', type=float, default=.25, help='points this close below the ceiling count as ceiling (popcorn/noise)')
    p.add_argument('--wall-thickness', type=float, default=.08, help='points this close to a wall plane count as wall')
    p.add_argument('--min-neighbours', type=int, default=8, help='object points need this many neighbours within 2.5 voxels')
    p.add_argument('--data-root', type=Path, help='stereo_export/ for object_photos.png (default: from the scan folder)')
    a = p.parse_args()
    out = a.output or a.dir.parent / 'objects'; (out / 'layers').mkdir(parents=True, exist_ok=True)
    o3d.utility.random.seed(0)  # RANSAC wall fits repeat exactly between runs

    cloud = o3d.io.read_point_cloud(str(a.dir / 'measured_points.ply')).voxel_down_sample(a.voxel)
    cloud, _ = cloud.remove_statistical_outlier(16, 2.5)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * a.voxel, max_nn=30))
    P = np.asarray(cloud.points); C = np.asarray(cloud.colors); N = np.asarray(cloud.normals).copy()
    poses = np.loadtxt(a.dir / 'poses.txt', ndmin=2).reshape(-1, 3, 4); ids = np.loadtxt(a.dir / 'frame_ids.txt', dtype=int, ndmin=1)
    cams = poses[:, :, 3]
    tree = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cams)))
    near = np.array([tree.search_knn_vector_3d(x, 1)[1][0] for x in P])
    N[np.einsum('ij,ij->i', N, cams[near] - P) < 0] *= -1  # normals face the camera that saw them
    print(f'{len(P):,} points after {a.voxel * 100:.0f} cm down-sampling, {len(cams)} cameras', flush=True)

    up = find_up(N, -poses[:, :, 1].mean(0))
    h = P @ up; nu = N @ up
    floor = layer_height(h[nu > .9], lowest=True); ceil = layer_height(h[nu < -.9], lowest=False)
    if floor is None:
        raise SystemExit('no floor found (was the floor filmed?)')
    if ceil is not None and ceil - floor < 1.8:
        ceil = None
    top = ceil if ceil is not None else np.percentile(h, 99.5)
    H = h - floor; room_h = top - floor
    print(f'floor at {floor:.2f}, ceiling {"at %.2f" % ceil if ceil is not None else "not found"}: height {room_h:.2f} m', flush=True)

    # walls: large vertical planes that rise most of the way to the ceiling (depth noise makes them ~10 cm thick)
    vert = np.abs(nu) < .2
    is_floor = H < .08; is_ceil = (h > top - a.ceiling_band) if ceil is not None else np.zeros(len(P), bool)
    is_wall = np.zeros(len(P), bool); walls = []
    cand = np.where(vert & ~is_floor & ~is_ceil)[0]
    for _ in range(16):
        if len(cand) < 500:
            break
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[cand]))
        plane, inl = pc.segment_plane(.05, 3, 1500)
        n = np.array(plane[:3]); inl = cand[np.array(inl)]
        if abs(n @ up) > .1 or len(inl) < 300:
            cand = np.setdiff1d(cand, inl); continue
        # keep the largest connected stretch along the wall
        dirn = unit(np.cross(n, up)); tt = P[inl] @ dirn; o = np.argsort(tt); gaps = np.diff(tt[o]) > .4
        seg = np.r_[0, np.cumsum(gaps)]; best = np.bincount(seg).argmax(); inl = inl[o[seg == best]]; tt = P[inl] @ dirn
        span = np.percentile(H[inl], 98) - np.percentile(H[inl], 2); width = np.ptp(tt)
        reaches_up = np.percentile(H[inl], 98) > .7 * room_h
        if span >= a.wall_min_span * room_h and width >= .8 and reaches_up:
            d = -plane[3]
            close = (np.abs(P @ n - d) < a.wall_thickness) & (np.abs(nu) < .5) & (P @ dirn >= tt.min() - .05) & (P @ dirn <= tt.max() + .05)
            is_wall |= close
            walls.append(dict(id=len(walls), points=int(close.sum()), length_m=round(float(width), 2), height_span_m=round(float(span), 2),
                              normal=np.round(n, 6).tolist(), d=round(float(d), 5), direction=np.round(dirn, 6).tolist(),
                              t_range=[round(float(tt.min()), 4), round(float(tt.max()), 4)],
                              _ends=P[inl][[np.argmin(tt), np.argmax(tt)]], _dir=dirn))
            cand = cand[~close[cand]]
        else:
            cand = np.setdiff1d(cand, inl)
    print(f'{len(walls)} walls', flush=True)

    # 2-D frame on the floor, turned so that the longest wall runs along x
    if walls:
        a1 = unit(max(walls, key=lambda w: w['length_m'])['_dir'])
    else:
        a1 = unit(np.cross(up, [1., 0, 0]) if abs(up[0]) < .9 else np.cross(up, [0, 1., 0]))
    a2 = np.cross(up, a1)
    XY = np.c_[P @ a1, P @ a2]
    for w in walls:
        e = w.pop('_ends'); w.pop('_dir'); w['end_a_xy'] = np.round([e[0] @ a1, e[0] @ a2], 3).tolist(); w['end_b_xy'] = np.round([e[1] @ a1, e[1] @ a2], 3).tolist()

    floor_xy = local_layer(XY, h, nu > .8, floor, True)
    ceil_xy = local_layer(XY, h, nu < -.8, top, False) if ceil is not None else np.full(len(P), top + 1)
    H = h - floor_xy  # height above the local floor
    is_floor = H < a.floor_band
    is_ceil = h > ceil_xy - a.ceiling_band if ceil is not None else np.zeros(len(P), bool)
    print(f'local floor varies {np.ptp(np.percentile(floor_xy, [5, 95])) * 100:.0f} cm, local ceiling '
          f'{np.ptp(np.percentile(ceil_xy, [5, 95])) * 100 if ceil is not None else 0:.0f} cm (5-95 %) over the map', flush=True)

    rest = ~(is_floor | is_ceil | is_wall)
    idx = np.where(rest)[0]
    # sparse points (stray depth noise) would chain separate objects together
    if len(idx):
        _, dense = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[idx])).remove_radius_outlier(a.min_neighbours, 2.5 * a.voxel)
        idx = idx[np.array(dense, int)]
    def dbscan(members, eps):
        if len(members) == 0:
            return []
        lab = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[members])).cluster_dbscan(eps, 10))
        return [members[lab == c] for c in range(lab.max() + 1)]

    def footprint(members):
        (_, _), (w, l), _ = cv2.minAreaRect(XY[members].astype(np.float32)); return w * l

    # large clusters are usually several things touching through noise: split them with a finer neighbour distance
    clusters, queue = [], [(m, a.eps) for m in dbscan(idx, a.eps)]
    while queue:
        m, eps = queue.pop()
        if footprint(m) > a.split_area and eps > .03:
            parts = [q for q in dbscan(m, eps * .7) if len(q) >= a.min_points]
            if len(parts) >= 2:
                queue += [(q, eps * .7) for q in parts]; continue
        clusters.append(m)
    wall_tree = o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[is_wall]))) if is_wall.any() else None
    objects = []; obj_id = np.full(len(P), -1)
    for m in clusters:
        if len(m) < a.min_points:
            continue
        hh = H[m]; xy = XY[m].astype(np.float32)
        if np.percentile(hh, 98) - np.percentile(hh, 2) < .05 and len(m) < 3 * a.min_points:
            continue  # flat speck
        (cx, cy), (w, l), rot = cv2.minAreaRect(xy)
        if w > l:
            w, l = l, w
        up_pts = m[nu[m] > .85]; surf = surf_area = None
        if len(up_pts) > 40:
            s = layer_height(H[up_pts], lowest=False, min_frac=.25)
            if s is not None:
                on = up_pts[np.abs(H[up_pts] - s) < .04]
                surf = s; surf_area = float(cv2.contourArea(cv2.convexHull(XY[on].astype(np.float32)))) if len(on) >= 3 else 0.
        dk = up_pts[(H[up_pts] > .6) & (H[up_pts] < .95)] if len(up_pts) else up_pts
        desk_area = float(cv2.contourArea(cv2.convexHull(XY[dk].astype(np.float32)))) if len(dk) >= 30 else 0.
        o = dict(id=len(objects), points=int(len(m)), desk_height_surface_area_m2=round(desk_area, 2), length_m=round(float(l), 2), width_m=round(float(w), 2),
                 bottom_m=round(float(np.percentile(hh, 2)), 2), top_m=round(float(np.percentile(hh, 98)), 2),
                 main_top_surface_m=None if surf is None else round(surf, 2), main_top_surface_area_m2=round(surf_area or 0, 2),
                 centre_xy=[round(float(cx), 3), round(float(cy), 3)], box_angle_deg=round(float(rot), 1),
                 centre_3d=np.round(P[m].mean(0), 3).tolist())
        if wall_tree is not None:
            sample = P[m][::max(1, len(m) // 200)]
            dw = np.array([np.sqrt(wall_tree.search_knn_vector_3d(x, 1)[2][0]) for x in sample])
            o['median_distance_to_wall_m'] = round(float(np.median(dw)), 2)
        o['guess'] = guess(o)
        if o.get('median_distance_to_wall_m', 9) < .15 and w < .3:
            o['guess'] = 'on or against a wall (curtain, towel, frame, shelf edge)'
        objects.append(o); obj_id[m] = o['id']
        o['_rect'] = cv2.minAreaRect(xy); o['_h'] = (float(np.percentile(h[m], 2)), float(np.percentile(h[m], 98)))  # absolute, along up
    # biggest first, ids renumbered
    objects.sort(key=lambda o: -o['points']); remap = {o['id']: k for k, o in enumerate(objects)}
    obj_id = np.array([remap.get(i, -1) for i in obj_id])
    for k, o in enumerate(objects):
        o['id'] = k
    print(f'{len(objects)} objects', flush=True)

    # --- 3-D boxes (upright, footprint rectangle x height) -------------------------------------
    def box_corners(o):
        pts2 = cv2.boxPoints(o['_rect'])
        b, t = o['_h']
        return np.array([x * a1 + y * a2 + z * up for z in (b, t) for x, y in pts2])
    lines = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]]
    ls = o3d.geometry.LineSet()
    for o in objects:
        corners = box_corners(o); o['box_corners_3d'] = np.round(corners, 3).tolist()
        part = o3d.geometry.LineSet(o3d.utility.Vector3dVector(corners), o3d.utility.Vector2iVector(lines))
        part.paint_uniform_color(PALETTE[o['id'] % len(PALETTE)]); ls += part

    # --- layers -----------------------------------------------------------------------------
    def save(name, mask, colour=None):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[mask]))
        pc.colors = o3d.utility.Vector3dVector(C[mask] if colour is None else colour if np.ndim(colour) == 2 else np.tile(colour, (mask.sum(), 1)))
        o3d.io.write_point_cloud(str(out / 'layers' / name), pc)
    tint = lambda col, t: np.clip(.55 * C[:, :1] * 1.6 + .45 * np.array(t), 0, 1)
    save('floor.ply', is_floor, tint(C, [.82, .66, .45])[is_floor]); save('ceiling.ply', is_ceil, tint(C, [.95, .92, .6])[is_ceil])
    save('walls.ply', is_wall, tint(C, [.45, .6, .9])[is_wall])
    om = obj_id >= 0; save('objects.ply', om, PALETTE[obj_id[om] % len(PALETTE)] * .75 + C[om] * .4)
    save('unassigned.ply', ~(is_floor | is_ceil | is_wall | om))
    o3d.io.write_line_set(str(out / 'layers/object_boxes.ply'), ls)

    # --- best photo per object ----------------------------------------------------------------
    scan = a.dir.parent; photos = []
    try:
        from common import open_session, frame_index, label
        cal = scan / 'calibration'; data = a.data_root or Path(json.loads((cal / 'stereo_calibration.json').read_text())['recording_root'])
        s = open_session(data, cal); fidx = frame_index(s); k = s.intrinsic; W_, H_ = s.size
        R = poses[:, :, :3]
        for o in objects:
            corners = np.array(o['box_corners_3d']); pts = P[obj_id == o['id']][::max(1, (obj_id == o['id']).sum() // 400)]
            best = (-1, None)
            for j in range(0, len(poses), 2):
                c = (pts - cams[j]) @ R[j]; z = c[:, 2]
                if np.median(z) < .5:
                    continue
                u = c[:, 0] / z * k[0, 0] + k[0, 2]; v = c[:, 1] / z * k[1, 1] + k[1, 2]
                inside = ((z > .3) & (u > 10) & (u < W_ - 10) & (v > 10) & (v < H_ - 10)).mean()
                cc = (corners.mean(0) - cams[j]) @ R[j]; off = np.hypot(cc[0] / cc[2] * k[0, 0], cc[1] / cc[2] * k[1, 1]) / W_ if cc[2] > 0 else 9
                score = inside - .5 * off - .05 * np.median(z)
                if score > best[0]:
                    best = (score, j)
            if best[1] is None:
                continue
            j = best[1]; o['best_frame'] = int(ids[j])
            img = cv2.cvtColor(s.clahe.apply(s.read_pair(fidx[int(ids[j])])[0]) if hasattr(s, 'clahe') else
                               cv2.createCLAHE(2., (8, 8)).apply(s.read_pair(fidx[int(ids[j])])[0]), cv2.COLOR_GRAY2BGR)
            c = (corners - cams[j]) @ R[j]
            if (c[:, 2] > .1).all():
                uv = np.c_[c[:, 0] / c[:, 2] * k[0, 0] + k[0, 2], c[:, 1] / c[:, 2] * k[1, 1] + k[1, 2]].astype(int)
                col = tuple(int(x) for x in (PALETTE[o['id'] % len(PALETTE)][::-1] * 255))
                for e in lines:
                    cv2.line(img, tuple(uv[e[0]]), tuple(uv[e[1]]), col, 2, cv2.LINE_AA)
            photos.append(label(img, f"#{o['id']} {o['guess'][:38]}  (frame {o['best_frame']})", .5))
    except Exception as e:  # photos are a convenience; the 3-D result does not depend on them
        print(f'object photos skipped: {e}', flush=True)
    if photos:
        while len(photos) % 4:
            photos.append(np.zeros_like(photos[0]))
        sheet = cv2.vconcat([cv2.hconcat(photos[i:i + 4]) for i in range(0, len(photos), 4)])
        cv2.imwrite(str(out / 'object_photos.png'), cv2.resize(sheet, None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA))

    # --- floor plan ------------------------------------------------------------------------------
    ppm = 120; lo = np.percentile(XY[is_floor | is_wall | om], 0.5, 0) - .5; hi = np.percentile(XY[is_floor | is_wall | om], 99.5, 0) + .5
    Wp, Hp = (np.ceil((hi - lo) * ppm)).astype(int)
    to_px = lambda xy: np.c_[(np.asarray(xy)[:, 0] - lo[0]) * ppm, (hi[1] - np.asarray(xy)[:, 1]) * ppm].astype(int)
    img = np.full((Hp, Wp, 3), 255, np.uint8)
    for x in np.arange(np.ceil(lo[0]), hi[0], 1.):
        cv2.line(img, tuple(to_px([[x, lo[1]]])[0]), tuple(to_px([[x, hi[1]]])[0]), (235, 235, 235), 1)
    for y in np.arange(np.ceil(lo[1]), hi[1], 1.):
        cv2.line(img, tuple(to_px([[lo[0], y]])[0]), tuple(to_px([[hi[0], y]])[0]), (235, 235, 235), 1)
    for mask, col in ((is_floor, (236, 222, 205)), (is_wall, (90, 70, 60))):
        q = to_px(XY[mask]); ok = (q[:, 0] >= 0) & (q[:, 0] < Wp) & (q[:, 1] >= 0) & (q[:, 1] < Hp); img[q[ok, 1], q[ok, 0]] = col
    img = cv2.erode(img, np.ones((2, 2), np.uint8))
    for o in objects:
        col = tuple(int(x) for x in (PALETTE[o['id'] % len(PALETTE)][::-1] * 255))
        q = to_px(XY[obj_id == o['id']]); ok = (q[:, 0] >= 0) & (q[:, 0] < Wp) & (q[:, 1] >= 0) & (q[:, 1] < Hp)
        layer = img.copy(); layer[q[ok, 1], q[ok, 0]] = col; img = cv2.addWeighted(layer, .6, img, .4, 0)
        box = to_px(cv2.boxPoints(o['_rect'])); cv2.polylines(img, [box.reshape(-1, 1, 2)], True, col, 2, cv2.LINE_AA)
    cam_xy = to_px(np.c_[cams @ a1, cams @ a2]); cv2.polylines(img, [cam_xy.reshape(-1, 1, 2)], False, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.circle(img, tuple(cam_xy[0]), 6, (0, 160, 0), -1)
    F_ = cv2.FONT_HERSHEY_SIMPLEX
    for o in objects:  # on the plan only "#id" (+ name for big objects); details go to the legend
        cpx = to_px([o['centre_xy']])[0]; col = tuple(int(x) for x in (PALETTE[o['id'] % len(PALETTE)][::-1] * 200))
        t_ = f"#{o['id']}" + (f" {o['guess'].split(' (')[0].split(' /')[0]}" if o['length_m'] * o['width_m'] > .6 else '')
        (tw, th_), _ = cv2.getTextSize(t_, F_, .5, 1); pos = (int(cpx[0] - tw / 2), int(cpx[1] + th_ / 2))
        cv2.rectangle(img, (pos[0] - 2, pos[1] - th_ - 3), (pos[0] + tw + 2, pos[1] + 4), (255, 255, 255), -1)
        cv2.putText(img, t_, pos, F_, .5, col, 1, cv2.LINE_AA)
    cv2.line(img, (20, Hp - 20), (20 + ppm, Hp - 20), (0, 0, 0), 3); cv2.putText(img, '1 m', (20, Hp - 28), F_, .5, (0, 0, 0), 1)
    rows_ = [f"#{o['id']:<2d} {o['guess'][:46]}" for o in objects]
    dims_ = [f"     {o['length_m']:.2f} x {o['width_m']:.2f} m, {o['bottom_m']:.2f}-{o['top_m']:.2f} m above floor" for o in objects]
    leg = np.full((max(Hp, 40 + 36 * len(objects)), 470, 3), 255, np.uint8)
    cv2.putText(leg, 'Objects (largest first)', (10, 24), F_, .55, (0, 0, 0), 1, cv2.LINE_AA)
    for i, o in enumerate(objects):
        y = 50 + 36 * i; col = tuple(int(x) for x in (PALETTE[o['id'] % len(PALETTE)][::-1] * 255))
        cv2.rectangle(leg, (10, y - 11), (22, y + 1), col, -1)
        cv2.putText(leg, rows_[i], (28, y), F_, .42, (0, 0, 0), 1, cv2.LINE_AA); cv2.putText(leg, dims_[i], (28, y + 15), F_, .38, (90, 90, 90), 1, cv2.LINE_AA)
    img = cv2.copyMakeBorder(img, 0, leg.shape[0] - Hp, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)); img = cv2.hconcat([img, leg])
    head = np.full((70, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"Top view. Room height {room_h:.2f} m (floor to {'ceiling' if ceil is not None else 'highest point'}). "
                f"{len(walls)} wall planes (dark), {len(objects)} objects.", (10, 25), F_, .5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(head, 'Light blue = floor seen. Grey line = camera path (green dot = start). Names are size-based guesses; see object_photos.png.',
                (10, 50), F_, .45, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / 'floor_plan.png'), cv2.vconcat([head, img]))

    # --- 3-D overview (software splatting, no window needed) -------------------------------------
    centre = np.median(P[is_floor | is_wall | om], 0); span = float(np.ptp(np.percentile(XY[is_floor | is_wall | om], [3, 97], 0), 0).max())
    views = []
    for az in (35, 215):
        d = np.cos(np.radians(az)) * a1 + np.sin(np.radians(az)) * a2; el = np.radians(50)
        z = unit(-(np.cos(el) * d) - np.sin(el) * up); x = unit(np.cross(z, up)); y = np.cross(z, x)
        eye = centre - z * span * 1.7; Wv, Hv = 900, 650; f = 560
        show = ~is_ceil & (h < floor + room_h - .3)  # ceiling and the top of the walls cut away
        Q = P[show] - eye; cz = Q @ z; ok = cz > .2
        u = (Q @ x / cz * f + Wv / 2).astype(int); v = (Q @ y / cz * f + Hv / 2).astype(int)
        col = np.full((show.sum(), 3), .55); col[is_floor[show]] = [.86, .80, .70]; col[is_wall[show]] = [.62, .66, .72]
        oi = obj_id[show]; col[oi >= 0] = PALETTE[oi[oi >= 0] % len(PALETTE)]
        shade = np.clip(.55 + .45 * np.abs(N[show] @ up), 0, 1)[:, None]; col = col * (.6 + .4 * shade)
        img3 = np.full((Hv, Wv, 3), 250, np.uint8); order = np.argsort(-cz)
        for du in (0, 1):
            for dv in (0, 1):
                uu, vv = u[order] + du, v[order] + dv; ins = ok[order] & (uu >= 0) & (uu < Wv) & (vv >= 0) & (vv < Hv)
                img3[vv[ins], uu[ins]] = (255 * col[order][ins][:, ::-1]).astype(np.uint8)
        for o in objects:
            c3 = np.array(o['box_corners_3d']).mean(0) + up * (o['_h'][1] - o['_h'][0]) / 2 - eye
            if c3 @ z > .2:
                pu, pv = int(c3 @ x / (c3 @ z) * f + Wv / 2), int(c3 @ y / (c3 @ z) * f + Hv / 2)
                t_ = f"#{o['id']}"; cv2.putText(img3, t_, (pu - 10, pv), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(img3, t_, (pu - 10, pv), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1, cv2.LINE_AA)
        views.append(label(img3, f'3-D view from {az} deg (ceiling cut away); colours and #ids as in floor_plan.png') if 'label' in dir() else img3)
    cv2.imwrite(str(out / 'objects_view.png'), cv2.hconcat(views))

    for o in objects:
        o.pop('_rect'); o.pop('_h')
    res = dict(source=str(a.dir), up=np.round(up, 5).tolist(), floor_axis_x=np.round(a1, 5).tolist(), floor_axis_y=np.round(a2, 5).tolist(),
               floor_height=round(floor, 3), ceiling_height=None if ceil is None else round(ceil, 3), room_height_m=round(float(room_h), 2),
               walls=walls, objects=objects,
               note='Objects are clusters of measured points that are not floor, ceiling or wall. Guesses come from size and height only; '
                    'check object_photos.png. Touching objects merge into one. Nothing unseen is added.')
    (out / 'objects.json').write_text(json.dumps(res, indent=2) + '\n')
    for o in objects:
        print(f"#{o['id']:2d} {o['guess']:<48} {o['length_m']:.2f} x {o['width_m']:.2f} m, {o['bottom_m']:.2f}-{o['top_m']:.2f} m high, "
              f"{o['points']} pts, photo frame {o.get('best_frame')}")
    print(out)


if __name__ == '__main__':
    main()
