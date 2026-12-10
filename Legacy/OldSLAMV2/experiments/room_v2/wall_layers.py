"""Wall surfaces from what the cameras SAW, not only from where stereo found depth.

Plain painted walls give little or noisy stereo depth, and small pose errors between frames spread one wall over
~20-40 cm, so the multi-frame point filter keeps few wall points. Here every wall plane from room_objects.py is cut
into --cell cells, and every --step-th posed frame votes for each cell it looks at (in the image, not grazing):
  hit        stereo depth at that pixel lies on the plane (within 8 cm + 3 % of distance)
  behind     depth is clearly BEHIND the plane -> the camera saw through it (open door, closet, window)
  in front   depth within --front-window pixels is clearly in front -> something blocks the view here (no vote)
  no depth   no stereo depth at that pixel -> the camera looked at it but it is plain (no texture)
Cells:
  measured     >= 2 hits and not an opening
  seen, plain  no depth in >= 3 frames, nothing in front, never seen through, within --max-reach of a measured cell
               on the same wall. Position comes from the plane (ESTIMATED); brightness is from the photos.
  opening      seen through in >= 2 frames and more often than hit -> left empty
  unseen       left empty
Each cell is painted with the mean contrast-equalised brightness of the photos that saw it, so tape marks show.

    python3 experiments/room_v2/wall_layers.py --objects results/scans/<name>/objects
Writes <objects>/layers/walls_measured.ply, walls_seen_plain.ply (meshes), <objects>/walls.png (each wall unrolled)
and adds per-wall counts to <objects>/walls.json.
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from common import open_session, frame_index, load_surface, Stereo
from fuse_room import MATCHERS


def unit(v):
    return v / np.linalg.norm(v)


def merge_walls(walls, up):
    """Parallel planes closer than 35 cm with overlapping extent are the same wall smeared by pose error."""
    groups = []
    for w in sorted(walls, key=lambda w: -w['points']):
        n = np.array(w['normal']); d = w['d']; t0, t1 = w['t_range']; dirn = np.array(w['direction'])
        for g in groups:
            s = np.sign(n @ g['n'])
            if abs(n @ g['n']) > .98 and abs(s * d - g['d']) < .35:
                tt = sorted(s * np.array([t0, t1]) * np.sign(dirn @ g['dir']) * s)
                if tt[0] < g['t'][1] + .3 and tt[1] > g['t'][0] - .3:
                    g['members'].append(w['id']); g['t'] = [min(g['t'][0], tt[0]), max(g['t'][1], tt[1])]; break
        else:
            groups.append(dict(n=n, d=d, dir=dirn, t=[t0, t1], members=[w['id']]))
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--objects', type=Path, required=True, help='room_objects.py output folder (objects.json)')
    p.add_argument('--final', type=Path, help='final/ folder (default: next to --objects)')
    p.add_argument('--cell', type=float, default=.025); p.add_argument('--step', type=int, default=2)
    p.add_argument('--front-window', type=int, default=21, help='pixels: depth this close around a pixel that is in front blocks the vote')
    p.add_argument('--extend', type=float, default=.4, help='look this far past the measured ends of each wall (m)')
    p.add_argument('--max-reach', type=float, default=1.0, help='plain cells must be this close to a measured cell (m)')
    p.add_argument('--paint', choices=['best', 'mean'], default='best',
                   help='best: each cell takes the brightness of its most frontal, closest view (sharp tape marks); mean: average of all views')
    a = p.parse_args()
    info = json.loads((a.objects / 'objects.json').read_text()); final = a.final or a.objects.parent / 'final'
    up = np.array(info['up']); floor, ceil = info['floor_height'], info['ceiling_height'] or info['floor_height'] + info['room_height_m']
    cal = a.objects.parent / 'calibration'; data = Path(json.loads((cal / 'stereo_calibration.json').read_text())['recording_root'])
    s = open_session(data, cal); idx = frame_index(s); st = Stereo(s, cal, max_depth=4.5, num_disp=112, **MATCHERS['E'])
    k = s.intrinsic; W, H = s.size; valid = st.valid[0]; clahe = cv2.createCLAHE(2., (8, 8))
    poses = load_surface(final); frames = sorted(poses)[::a.step]
    P = np.asarray(o3d.io.read_point_cloud(str(final / 'measured_points.ply')).points)

    walls = []
    for g in merge_walls(info['walls'], up):
        n = unit(g['n'] - (g['n'] @ up) * up); u = unit(np.cross(n, up))
        # plane position: densest offset of measured points near the merged plane
        off = P @ n; near = np.abs(off - g['d']) < .35
        hist, edges = np.histogram(off[near], np.arange(g['d'] - .35, g['d'] + .36, .02))
        d = float(edges[np.argmax(np.convolve(hist, [1, 2, 1], 'same'))] + .01)
        t = np.sort(np.array(g['t']) * np.sign(np.array(g['dir']) @ u))
        ts = np.arange(t[0] - a.extend, t[1] + a.extend, a.cell) + a.cell / 2; hs = np.arange(floor, ceil, a.cell) + a.cell / 2
        T, Hh = np.meshgrid(ts, hs)
        X = n * d + T.ravel()[:, None] * u + Hh.ravel()[:, None] * up
        walls.append(dict(members=g['members'], n=n, d=d, u=u, shape=T.shape, X=X, t0=ts[0], h0=hs[0],
                          hit=np.zeros(len(X)), behind=np.zeros(len(X)), nodepth=np.zeros(len(X)), gsum=np.zeros(len(X)), gw=np.zeros(len(X)),
                          best_w=np.zeros(len(X)), best_g=np.full(len(X), 128.)))
    print(f"{len(info['walls'])} wall planes -> {len(walls)} walls after merging; {len(frames)} frames", flush=True)

    for i, f in enumerate(frames):
        left, right = s.read_pair(idx[f]); dep = st.depth(left, right); img = clahe.apply(left).astype(np.float32)
        # nearest depth around each pixel: something closer nearby means a thing stands in front of the wall here
        near_dep = cv2.erode(np.where(np.isfinite(dep), dep, 99.).astype(np.float32), np.ones((a.front_window, a.front_window), np.uint8))
        R, c = poses[f][:3, :3], poses[f][:3, 3]
        for w in walls:
            cam = (w['X'] - c) @ R; z = cam[:, 2]; ok = z > .3
            uu = np.full(len(z), -1); vv = np.full(len(z), -1)
            uu[ok] = np.rint(cam[ok, 0] / z[ok] * k[0, 0] + k[0, 2]); vv[ok] = np.rint(cam[ok, 1] / z[ok] * k[1, 1] + k[1, 2])
            ok &= (uu >= 2) & (uu < W - 2) & (vv >= 2) & (vv < H - 2)
            ray = w['X'] - c; cosang = np.abs(ray @ w['n']) / np.linalg.norm(ray, axis=1)
            ok &= cosang > .3
            j = np.flatnonzero(ok)
            if not len(j):
                continue
            j = j[valid[vv[j], uu[j]]]
            dp = dep[vv[j], uu[j]]; zj = z[j]; fin = np.isfinite(dp); diff = np.where(fin, dp - zj, 0)
            tol = .08 + .03 * zj
            clear = near_dep[vv[j], uu[j]] > zj - tol - .15  # nothing clearly in front within the window
            hit = fin & (np.abs(diff) <= tol) & clear; behind = fin & (diff > tol + .15) & clear; nod = ~fin & clear
            w['hit'][j[hit]] += 1; w['behind'][j[behind]] += 1; w['nodepth'][j[nod]] += 1
            seen = j[hit | nod]; wt = cosang[seen] / zj[hit | nod]
            gv = img[vv[seen], uu[seen]]
            w['gsum'][seen] += wt * gv; w['gw'][seen] += wt
            better = wt > w['best_w'][seen]; w['best_w'][seen[better]] = wt[better]; w['best_g'][seen[better]] = gv[better]
        if i % 50 == 0:
            print(f'frame {i}/{len(frames)}', flush=True)

    meas_mesh, plain_mesh = o3d.geometry.TriangleMesh(), o3d.geometry.TriangleMesh()
    sheets, stats = [], []
    for wi, w in enumerate(walls):
        hit, beh, nod = w['hit'], w['behind'], w['nodepth']
        opening = (beh >= 2) & (beh > hit)
        measured = (hit >= 2) & ~opening
        grid_m = measured.reshape(w['shape']).astype(np.uint8)
        reach = int(round(a.max_reach / a.cell))
        close = cv2.dilate(grid_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))).ravel() > 0
        plain = (nod >= 3) & (beh == 0) & ~measured & ~opening & close
        grey = (w['best_g'] if a.paint == 'best' else np.where(w['gw'] > 0, w['gsum'] / np.maximum(w['gw'], 1e-9), 128)) / 255.
        # quads
        half_u, half_h = w['u'] * a.cell / 2, up * a.cell / 2
        for mask, mesh, tint in ((measured, meas_mesh, None), (plain, plain_mesh, np.array([.55, .7, 1.]))):
            ids = np.flatnonzero(mask)
            if not len(ids):
                continue
            cen = w['X'][ids]; V = np.concatenate([cen - half_u - half_h, cen + half_u - half_h, cen + half_u + half_h, cen - half_u + half_h])
            m = len(ids); a0, a1, a2, a3 = np.arange(m), np.arange(m) + m, np.arange(m) + 2 * m, np.arange(m) + 3 * m
            F = np.concatenate([np.c_[a0, a1, a2], np.c_[a0, a2, a3]])
            g = np.clip(grey[ids] * 1.2, 0, 1)[:, None] * (np.ones(3) if tint is None else .55 + .45 * tint)
            part = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
            part.vertex_colors = o3d.utility.Vector3dVector(np.tile(g, (4, 1))); mesh += part
        # unrolled picture of this wall (floor at the bottom)
        sh = w['shape']; G = (np.clip(grey * 1.2, 0, 1) * 255).astype(np.uint8)
        pic = np.full((sh[0] * sh[1], 3), 255, np.uint8)
        pic[measured] = np.c_[G, G, G][measured]
        pic[plain] = (np.c_[G, G, G][plain] * np.array([1., .78, .6]) ).astype(np.uint8)  # BGR: blue tint = estimated position
        pic[opening] = (40, 40, 200)
        pic = cv2.flip(pic.reshape(sh[0], sh[1], 3), 0); pic = cv2.resize(pic, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cell_area = a.cell ** 2
        st_ = dict(wall=wi, merged_planes=w['members'], width_m=round(sh[1] * a.cell, 2), measured_m2=round(measured.sum() * cell_area, 2),
                   seen_plain_m2=round(plain.sum() * cell_area, 2), opening_m2=round(opening.sum() * cell_area, 2),
                   seen_cells_any=int(((hit + nod + beh) > 0).sum()))
        stats.append(st_)
        bar = np.full((24, pic.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, f"wall {wi}: measured {st_['measured_m2']} m2, plain {st_['seen_plain_m2']} m2, opening {st_['opening_m2']} m2",
                    (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1, cv2.LINE_AA)
        sheets.append(cv2.vconcat([bar, pic]))
        print(st_, flush=True)
    for mesh, name in ((meas_mesh, 'walls_measured.ply'), (plain_mesh, 'walls_seen_plain.ply')):
        mesh.compute_vertex_normals(); o3d.io.write_triangle_mesh(str(a.objects / 'layers' / name), mesh)
    width = max(x.shape[1] for x in sheets)
    sheets = [cv2.copyMakeBorder(x, 0, 8, 0, width - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in sheets]
    legend = np.full((40, width, 3), 255, np.uint8)
    cv2.putText(legend, f'Each wall unrolled, floor at the bottom ({a.cell * 100:.1f} cm cells). Grey = measured depth. Blue-grey = camera saw it, plain, no depth:',
                (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(legend, 'position from the wall plane (estimated), brightness from photos. Red = seen through (door/closet opening). White = not seen.',
                (4, 33), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(a.objects / 'walls.png'), cv2.vconcat([legend] + sheets))
    (a.objects / 'walls.json').write_text(json.dumps(dict(cell_m=a.cell, frames=len(frames), walls=stats,
        note='measured = stereo depth on the plane in >= 2 frames; seen_plain = looked at, no depth, nothing in front, never seen through: '
             'position ESTIMATED from the plane, brightness from photos; opening = depth behind the plane.'), indent=2) + '\n')
    print(a.objects / 'walls.png')


if __name__ == '__main__':
    main()
