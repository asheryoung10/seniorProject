"""Render a measured mesh in the look of a LiDAR map: dense points on black, green by height, additive glow.
Display only; the points are samples of the measured surface, nothing added.

    python3 experiments/room_v2/lidar_style.py SURFACE_DIR OUT.png [--points 1500000]"""
import argparse
import cv2, numpy as np
from common import *


def main():
    p = argparse.ArgumentParser(); p.add_argument('surface', type=Path); p.add_argument('out', type=Path); p.add_argument('--points', type=int, default=1500000)
    a = p.parse_args()
    mesh = o3d.io.read_triangle_mesh(str(a.surface / 'mesh.ply')); poses = load_surface(a.surface)
    up = -np.mean([q[:3, 1] for q in poses.values()], 0); up /= np.linalg.norm(up)
    o3d.utility.random.seed(0); P = np.asarray(mesh.sample_points_uniformly(a.points).points)
    h = P @ up; cam_h = float(np.median([q[:3, 3] @ up for q in poses.values()]))
    P, h = P[h < cam_h + .35], h[h < cam_h + .35]  # drop the ceiling so the room can be seen from above
    lo, hi = np.percentile(h, [2, 98]); hn = np.clip((h - lo) / (hi - lo), 0, 1)
    centre = np.median(P, 0); a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
    r = float(np.percentile(np.linalg.norm(np.c_[(P - centre) @ a1, (P - centre) @ a2], axis=1), 95))
    W, H = 1400, 800; tiles = []
    for ang in (35, 215):
        d = np.cos(np.radians(ang)) * a1 + np.sin(np.radians(ang)) * a2; eye = centre + 2.2 * r * d + 2.4 * r * up
        z = centre - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
        c = (P - eye) @ np.c_[x, y, z]; ok = c[:, 2] > .1; f = .75 * W
        u = (c[ok, 0] / c[ok, 2] * f + W / 2).astype(int); v = (c[ok, 1] / c[ok, 2] * f + H / 2).astype(int); ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        hh = hn[ok][ins]; dist = c[ok, 2][ins]
        acc = np.zeros((H, W, 3), np.float32)
        colour = np.c_[.15 + .25 * hh, .55 + .45 * (1 - hh), .25 * (1 - hh) + .35 * hh * 0][:, [2, 1, 0]]  # BGR: green low, yellow-green high
        colour[:, 2] += .55 * hh  # red rises with height -> warm tops like the reference
        wgt = (1.5 / np.maximum(dist, .5)) ** 2
        np.add.at(acc, (v[ins], u[ins]), colour * wgt[:, None])
        glow = cv2.GaussianBlur(acc, (0, 0), 3) * 2.5 + acc
        img = 1 - np.exp(-glow * .9)
        tiles.append((255 * np.clip(img, 0, 1) ** .8).astype(np.uint8))
    cv2.imwrite(str(a.out), cv2.vconcat(tiles)); print(a.out)


if __name__ == '__main__':
    main()
