"""Put the point cloud next to the recording: for chosen frames, the camera photo (left) and the cloud rendered from that
frame's estimated camera pose (right). If the scan is good, both look alike.

    python3 experiments/room_v2/photo_vs_cloud.py --cloud results/scans/<name>/final/measured_points.ply \
        --surface-dir results/scans/<name>/final --data-root REC/stereo_export --calibration-dir results/scans/<name>/calibration \
        --frames 110 140 392 486 --output compare.png
"""
import argparse

import cv2
import numpy as np
from common import *


def splat(P, C, pose, k, size=(640, 400), radius_m=.008):
    """Z-buffered point render: each point is a square whose size follows its distance (about radius_m wide)."""
    w, h = size
    R, t = pose[:3, :3], pose[:3, 3]
    Q = (P - t) @ R; z = Q[:, 2]; ok = z > .15
    Q, z, C = Q[ok], z[ok], C[ok]
    u = Q[:, 0] / z * k[0, 0] + k[0, 2]; v = Q[:, 1] / z * k[1, 1] + k[1, 2]
    r = np.clip(np.ceil(radius_m * k[0, 0] / z), 1, 6).astype(int)
    img = np.full((h, w, 3), (40, 30, 26), np.uint8); zb = np.full((h, w), np.inf, np.float32)
    order = np.argsort(-z)  # far first, near overwrites
    u, v, r, z, C = u[order].astype(int), v[order].astype(int), r[order], z[order], C[order]
    col = (255 * np.clip(C, 0, 1)).astype(np.uint8)[:, ::-1]
    for rr in range(1, r.max() + 1):
        sel = r >= rr
        for du in range(-(rr // 2), rr - rr // 2):
            for dv in range(-(rr // 2), rr - rr // 2):
                uu, vv = u[sel] + du, v[sel] + dv; ins = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                img[vv[ins], uu[ins]] = col[sel][ins]
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cloud', type=Path, nargs='+', required=True, help='one or more clouds; each gets a column')
    p.add_argument('--surface-dir', type=Path, required=True); p.add_argument('--data-root', required=True)
    p.add_argument('--calibration-dir', type=Path, required=True); p.add_argument('--frames', type=int, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    poses = load_surface(a.surface_dir); s = open_session(a.data_root, a.calibration_dir); idx = frame_index(s); k = s.intrinsic
    clouds = []
    for c in a.cloud:
        pc = o3d.io.read_point_cloud(str(c)); clouds.append((c, np.asarray(pc.points), np.asarray(pc.colors)))
    rows = []
    for f in a.frames:
        f = min(poses, key=lambda x: abs(x - f))
        left, _ = s.read_pair(idx[f]); clahe = cv2.createCLAHE(2., (8, 8))
        tiles = [label(clahe.apply(left), f'photo, frame {f}')]
        for c, P, C in clouds:
            tiles.append(label(splat(P, C, poses[f], k), f'{c.parent.name}/{c.name} ({len(P):,} pts) from the same pose'))
        rows.append(cv2.hconcat(tiles))
    cv2.imwrite(str(a.output), cv2.vconcat(rows)); print('wrote', a.output)


if __name__ == '__main__':
    main()
