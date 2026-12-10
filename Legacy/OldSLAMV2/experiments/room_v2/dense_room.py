"""Dense, photo-coloured point cloud for walking through the room (Open3D Fly mode, W/A/S/D).

Every posed frame is back-projected from its own stereo depth (matcher E, one sample per matched pixel). A point is
kept when the depth maps of nearby frames in time (--neighbours on each side) agree with it: it projects into at
least --min-agree of them and lands within the stereo depth tolerance. Nearby frames share almost the same pose
error, so this removes stereo mismatches without needing the whole recording to line up to 1 cm (the rule in
dense_points.py, which drops most plain walls and floor).
Kept points are merged into --voxel cells (mean position, mean contrast-equalised brightness). Nothing is added
where no camera measured depth.

    python3 experiments/room_v2/dense_room.py --data-root REC/stereo_export --calibration-dir CAL --surface-dir FINAL \
        --output results/scans/<name>/dense/room_points.ply
"""
import argparse, json, time

import cv2
import numpy as np
from common import *
from fuse_room import MATCHERS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', required=True); p.add_argument('--calibration-dir', required=True, type=Path)
    p.add_argument('--surface-dir', required=True, type=Path, help='folder with poses.txt and frame_ids.txt')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--matcher', default='E', choices=sorted(MATCHERS))
    p.add_argument('--voxel', type=float, default=.008)
    p.add_argument('--neighbours', type=int, default=3, help='posed frames on each side used for the agreement check')
    p.add_argument('--max-id-gap', type=int, default=12, help='neighbours must be within this many recording frames')
    p.add_argument('--min-agree', type=int, default=2)
    p.add_argument('--tol-px', type=float, default=1.5, help='allowed disparity error (full-resolution pixels)')
    p.add_argument('--max-depth', type=float, default=4.5)
    a = p.parse_args()
    poses = load_surface(a.surface_dir); s = open_session(a.data_root, a.calibration_dir); idx = frame_index(s); k = s.intrinsic
    st = Stereo(s, a.calibration_dir, max_depth=a.max_depth, num_disp=112, **MATCHERS[a.matcher])
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    stride = 2 if MATCHERS[a.matcher].get('scale', 1) <= .5 else 1
    v, u = np.mgrid[stride // 2:400:stride, stride // 2:640:stride]
    ids = sorted(poses); clahe = cv2.createCLAHE(2., (8, 8))

    t0 = time.time(); depth, grey = {}, {}
    for n, f in enumerate(ids):
        left, right = s.read_pair(idx[f])
        depth[f] = st.depth(left, right).astype(np.float32); grey[f] = clahe.apply(left)
        if n % 100 == 0:
            print(f'depth {n}/{len(ids)}  {time.time() - t0:.0f} s', flush=True)

    acc_keys, acc = [], []          # per chunk: unique voxel keys and [count, sum x, y, z, sum grey]
    kept = total = 0

    def reduce(keys, vals):
        uk, inv = np.unique(keys, return_inverse=True)
        out = np.zeros((len(uk), vals.shape[1])); np.add.at(out, inv.ravel(), vals)
        return uk, out
    for n, f in enumerate(ids):
        d = depth[f][v, u]; ok = np.isfinite(d)
        z = d[ok]; cam = np.c_[(u[ok] - cx) * z / fx, (v[ok] - cy) * z / fy, z]
        W = cam @ poses[f][:3, :3].T + poses[f][:3, 3]
        agree = np.zeros(len(W), np.int16)
        nb = [g for g in ids[max(0, n - a.neighbours):n] + ids[n + 1:n + 1 + a.neighbours] if abs(g - f) <= a.max_id_gap]
        for g in nb:
            Q = (W - poses[g][:3, 3]) @ poses[g][:3, :3]; zg = Q[:, 2]
            with np.errstate(divide='ignore', invalid='ignore'):
                ug = np.round(Q[:, 0] / zg * fx + cx); vg = np.round(Q[:, 1] / zg * fy + cy)
            inside = (zg > .2) & (ug >= 0) & (ug < 640) & (vg >= 0) & (vg < 400)
            dg = np.full(len(W), np.nan, np.float32)
            dg[inside] = depth[g][vg[inside].astype(int), ug[inside].astype(int)]
            tol = zg ** 2 * a.tol_px / st.fb + .01
            agree += (np.abs(dg - zg) < tol)
        keep = agree >= a.min_agree
        total += len(W); kept += int(keep.sum())
        W = W[keep]; g_ = grey[f][v[ok][keep], u[ok][keep]].astype(np.float64)
        key = np.floor(W / a.voxel).astype(np.int64); key = (key[:, 0] + 2 ** 20) * 2 ** 42 + (key[:, 1] + 2 ** 20) * 2 ** 21 + (key[:, 2] + 2 ** 20)
        acc_keys.append(key); acc.append(np.c_[np.ones(len(W)), W, g_])
        if len(acc_keys) >= 40 or n == len(ids) - 1:
            uk, out = reduce(np.concatenate(acc_keys), np.concatenate(acc)); acc_keys, acc = [uk], [out]
        if n % 100 == 0:
            print(f'points {n}/{len(ids)}  kept {kept / max(total, 1):.0%}  {time.time() - t0:.0f} s', flush=True)
    keys, out = acc_keys[0], acc[0]
    pts = out[:, 1:4] / out[:, :1]; g = np.clip(out[:, 4] / out[:, 0] / 255 * 1.25, 0, 1)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)); cloud.colors = o3d.utility.Vector3dVector(np.repeat(g[:, None], 3, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True); o3d.io.write_point_cloud(str(a.output), cloud)
    info = dict(points=len(pts), frames=len(ids), matcher=a.matcher, voxel_m=a.voxel, neighbours=a.neighbours, min_agree=a.min_agree,
                tol_px=a.tol_px, samples=total, samples_kept=kept, seconds=round(time.time() - t0))
    a.output.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n'); print(info)


if __name__ == '__main__':
    main()
