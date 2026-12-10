"""Room walls from the raw per-frame stereo depth (not the fused mesh).

Plain painted walls give sparse, noisy single-frame depth (about +-10% at 2 m). TSDF fusion carves such
surfaces away, but the raw points of hundreds of frames still pile up around each wall. Here:

1. Depth points of every --step-th posed frame (matcher E, stride 4 px) go into a 5 cm voxel grid that
   counts how many frames saw each voxel.
2. Up and the floor height come from fit_room_planes.py (planes.json). The wall direction is the
   rotation that makes the horizontal point distribution most peaked along two orthogonal axes.
3. Along each axis, voxels seen by >= --min-frames frames are histogrammed (0.2-2.2 m above the floor).
   The wall on each side is the outermost peak holding at least --peak-fraction of that axis' largest
   peak and lying beyond the camera path.
4. Layers (separate files, --output):
     box_walls_supported.ply  10 cm cells of each wall plane with raw-depth support within +-12 cm,
                               seen by >= --min-frames frames (not interpolated)
     box_walls_gap_filled.ply holes narrower than --max-gap inside that support (inferred)
     box_floor_supported.ply / box_ceiling_supported.ply  same rule for floor and ceiling
     room_outline.ply         line set of the box edges (inferred)
     room_box.json, room_box_plan.png
Open doors and the space behind furniture stay empty: a cell is only kept when depth landed on that plane.
"""
import argparse, json
import cv2, numpy as np
from common import *
from build_global_map import load_component
from fuse_room import MATCHERS
from fit_room_planes import cells_to_mesh


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', required=True); p.add_argument('--calibration-dir', required=True, type=Path)
    p.add_argument('--poses-dir', required=True, type=Path); p.add_argument('--planes', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path); p.add_argument('--component', type=int, default=0)
    p.add_argument('--step', type=int, default=2); p.add_argument('--min-frames', type=int, default=3)
    p.add_argument('--peak-fraction', type=float, default=.3); p.add_argument('--cell', type=float, default=.10)
    p.add_argument('--max-gap', type=float, default=.40); p.add_argument('--band', type=float, default=.12)
    a = p.parse_args()
    info = json.loads((a.planes / 'planes.json').read_text()); up = np.array(info['floor_normal_up']); fd = info['floor_d']
    ceil_rows = [r for r in info['planes'] if r['kind'] == 'ceiling' and r['status'] == 'modelled']
    _, ids, poses = load_component(a.poses_dir / 'loop_closure/optimized_poses.csv', a.component)
    s = open_session(a.data_root, a.calibration_dir); idx = frame_index(s)
    st = Stereo(s, a.calibration_dir, max_depth=5, num_disp=112, **MATCHERS['E']); k = s.intrinsic
    vox = .05; keys_all = []
    v, u = np.mgrid[0:400:4, 0:640:4]
    for n, (f, pose) in enumerate(zip(ids[::a.step], poses[::a.step])):
        d = st.depth(*s.read_pair(idx[int(f)]))[v, u]; ok = np.isfinite(d)
        cam = np.c_[(u[ok] - k[0, 2]) * d[ok] / k[0, 0], (v[ok] - k[1, 2]) * d[ok] / k[1, 1], d[ok]]
        w = cam @ pose[:3, :3].T + pose[:3, 3]
        keys_all.append(np.unique(np.floor(w / vox).astype(np.int32), axis=0))  # one vote per frame and voxel
        if n % 100 == 0: print(f'depth {n}/{len(ids[::a.step])}', flush=True)
    keys, counts = np.unique(np.concatenate(keys_all), axis=0, return_counts=True)
    a.output.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.output / 'raw_voxels.npz', keys=keys, counts=counts, voxel=vox)
    P = (keys + .5) * vox; seen = counts >= a.min_frames; P, C = P[seen], counts[seen]
    h = P @ up + fd
    a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
    cams = poses[:, :3, 3]; centre = np.median(cams, 0)
    band = (h > .2) & (h < 2.2); Q = np.c_[(P[band] - centre) @ a1, (P[band] - centre) @ a2]; Wt = C[band].astype(float)
    def peakiness(theta):
        c, s_ = np.cos(theta), np.sin(theta); x, y = Q @ [c, s_], Q @ [-s_, c]
        hx, _ = np.histogram(x, bins=np.arange(-6, 6, .05), weights=Wt); hy, _ = np.histogram(y, bins=np.arange(-6, 6, .05), weights=Wt)
        return float((hx ** 2).sum() + (hy ** 2).sum())
    thetas = np.radians(np.arange(0, 90, .5)); score = [peakiness(t) for t in thetas]; theta = float(thetas[int(np.argmax(score))])
    ex = np.cos(theta) * a1 + np.sin(theta) * a2; ey = np.cross(up, ex)
    report = dict(frames=int(len(ids[::a.step])), voxels_seen=int(len(P)), theta_deg=float(np.degrees(theta)), walls={})
    walls = {}
    for name, axis in (('x', ex), ('y', ey)):
        x = (P[band] - centre) @ axis; hist, edges = np.histogram(x, bins=np.arange(-6, 6.001, .05), weights=Wt)
        sm = np.convolve(hist, np.ones(3) / 3, 'same'); mids = (edges[:-1] + edges[1:]) / 2
        peaks = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] >= a.peak_fraction * sm.max()]
        cam_lo, cam_hi = np.percentile(cams @ axis - centre @ axis, [2, 98])
        lo = [i for i in peaks if mids[i] < cam_lo]; hi = [i for i in peaks if mids[i] > cam_hi]
        for side, cand in (('min', lo), ('max', hi)):
            if not cand: report['walls'][f'{name}{side}'] = dict(found=False); continue
            i = min(cand) if side == 'min' else max(cand)
            walls[f'{name}{side}'] = (axis, float(mids[i]))
            report['walls'][f'{name}{side}'] = dict(found=True, position_m=float(mids[i]), peak_weight=float(sm[i]), peak_fraction_of_axis_max=float(sm[i] / sm.max()))
        report[f'histogram_{name}'] = dict(centres=mids[::2].round(3).tolist(), weight=sm[::2].round(1).tolist())
    ceil_h = float(ceil_rows[0]['height_above_floor_m']) if ceil_rows else float(np.percentile(h, 99))
    report['ceiling_height_m'] = ceil_h; report['ceiling_from'] = 'planes.json ceiling plane' if ceil_rows else '99th percentile of point height'
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(a.max_gap / 2 / a.cell)) + 1,) * 2)
    layers = {n: o3d.geometry.TriangleMesh() for n in ('walls_sup', 'walls_gap', 'floor_sup', 'ceil_sup')}
    def plane_cells(dist, u_, v_, u_rng, v_rng):
        sel = np.abs(dist) < a.band
        lo_u, lo_v = u_rng[0], v_rng[0]; shape = (int((v_rng[1] - lo_v) / a.cell) + 1, int((u_rng[1] - lo_u) / a.cell) + 1)
        ij = np.c_[np.floor((u_[sel] - lo_u) / a.cell), np.floor((v_[sel] - lo_v) / a.cell)].astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < shape[1]) & (ij[:, 1] < shape[0])
        have = np.zeros(shape, np.uint8); have[ij[ok, 1], ij[ok, 0]] = 1
        closed = cv2.morphologyEx(have, cv2.MORPH_CLOSE, kernel); return have, (closed == 1) & (have == 0)
    if len(walls) == 4:
        xs = (walls['xmin'][1], walls['xmax'][1]); ys = (walls['ymin'][1], walls['ymax'][1])
        report['room_size_m'] = dict(x=xs[1] - xs[0], y=ys[1] - ys[0], area_m2=(xs[1] - xs[0]) * (ys[1] - ys[0]))
        base = centre - (centre @ up + fd) * up
        for key, (axis, pos) in walls.items():
            other = ey if axis is ex else ex; rng = ys if axis is ex else xs
            dist = (P - centre) @ axis - pos; u_ = (P - centre) @ other
            have, gap = plane_cells(dist, u_, h, rng, (0, ceil_h))
            origin = base + pos * axis + rng[0] * other
            tint = np.array([.62, .75, .95])
            layers['walls_sup'] += cells_to_mesh(have == 1, np.broadcast_to(tint, (*have.shape, 3)), origin, other, up, a.cell)
            layers['walls_gap'] += cells_to_mesh(gap, np.broadcast_to(np.array([.85, .25, .12]), (*have.shape, 3)), origin, other, up, a.cell)
            report['walls'][key].update(supported_area_m2=float(have.sum() * a.cell ** 2), gap_filled_area_m2=float(gap.sum() * a.cell ** 2),
                                        wall_area_m2=float(have.size * a.cell ** 2))
        for name, hgt, tint in (('floor_sup', 0., (.85, .66, .42)), ('ceil_sup', ceil_h, (.8, .8, .7))):
            have, _ = plane_cells(h - hgt, (P - centre) @ ex, (P - centre) @ ey, xs, ys)
            layers[name] += cells_to_mesh(have == 1, np.broadcast_to(np.array(tint), (*have.shape, 3)), base + hgt * up + xs[0] * ex + ys[0] * ey, ex, ey, a.cell)
            report[name.replace('_sup', '') + '_supported_fraction'] = float(have.mean())
        corners = [base + x * ex + y * ey for x, y in ((xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1]))]
        pts = np.array(corners + [c + ceil_h * up for c in corners])
        lines = [[i, (i + 1) % 4] for i in range(4)] + [[4 + i, 4 + (i + 1) % 4] for i in range(4)] + [[i, i + 4] for i in range(4)]
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts), o3d.utility.Vector2iVector(lines)); ls.paint_uniform_color([.95, .8, .2])
        a.output.mkdir(parents=True, exist_ok=True); o3d.io.write_line_set(str(a.output / 'room_outline.ply'), ls)
        report['corners_floor'] = np.array(corners).tolist()
    a.output.mkdir(parents=True, exist_ok=True)
    for n, f in (('walls_sup', 'box_walls_supported.ply'), ('walls_gap', 'box_walls_gap_filled.ply'), ('floor_sup', 'box_floor_supported.ply'), ('ceil_sup', 'box_ceiling_supported.ply')):
        o3d.io.write_triangle_mesh(str(a.output / f), layers[n])
    report.update(up=up.tolist(), floor_d=fd, axes=dict(x=ex.tolist(), y=ey.tolist()), centre=centre.tolist(), min_frames=a.min_frames, band_m=a.band,
                  note='Walls/floor/ceiling are planes placed where raw single-frame depth accumulates; supported cells contain such depth, gap cells do not.')
    (a.output / 'room_box.json').write_text(json.dumps(report, indent=2) + '\n')
    # plan figure: raw voxel density at wall height, chosen walls, camera path
    S = 700; span = 2 * float(np.percentile(np.abs(Q), 99.5)) + .6; img = np.zeros((S, S), np.float32)
    rot = np.c_[(P[band] - centre) @ ex, (P[band] - centre) @ ey]; px = ((rot / span + .5) * S).astype(int); ok = (px >= 0).all(1) & (px < S).all(1)
    np.add.at(img, (S - 1 - px[ok, 1], px[ok, 0]), Wt[ok]); img = np.log1p(img); img = (255 * img / max(img.max(), 1e-6)).astype(np.uint8)
    out = cv2.applyColorMap(img, cv2.COLORMAP_BONE); out[img == 0] = (25, 20, 18)
    cp = np.c_[(cams - centre) @ ex, (cams - centre) @ ey]; cpx = np.c_[(cp[:, 0] / span + .5) * S, S - 1 - (cp[:, 1] / span + .5) * S]
    for p_, q_ in zip(cpx[:-1], cpx[1:]):
        if np.linalg.norm(p_ - q_) < 30: cv2.line(out, tuple(np.int32(p_)), tuple(np.int32(q_)), (90, 90, 230), 1)
    if 'corners_floor' in report:
        c4 = np.array([[x, y] for x, y in ((xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1]))])
        c4 = np.c_[(c4[:, 0] / span + .5) * S, S - 1 - (c4[:, 1] / span + .5) * S].astype(np.int32)
        cv2.polylines(out, [c4.reshape(-1, 1, 2)], True, (40, 200, 245), 2, cv2.LINE_AA)
        r = report['room_size_m']; cv2.putText(out, f"walls {r['x']:.2f} x {r['y']:.2f} m, ceiling {ceil_h:.2f} m", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, .55, (40, 200, 245), 1, cv2.LINE_AA)
    bar = int(S / span); cv2.line(out, (12, S - 14), (12 + bar, S - 14), (255, 255, 255), 2); cv2.putText(out, '1 m', (16, S - 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
    cv2.imwrite(str(a.output / 'room_box_plan.png'), label(out, 'raw depth seen by >= %d frames, 0.2-2.2 m above floor; red = camera path; yellow = fitted walls' % a.min_frames))
    print(json.dumps({k_: v_ for k_, v_ in report.items() if k_ in ('theta_deg', 'walls', 'room_size_m', 'ceiling_height_m', 'floor_supported_fraction', 'ceil_supported_fraction')}, indent=1))


if __name__ == '__main__':
    main()
