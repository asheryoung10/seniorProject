"""Diagnostic floor-plan slice: mesh surface between two heights above the floor, seen from above,
coloured by the horizontal direction it faces (hue). Straight walls show as straight single-colour lines."""
import sys, json
import cv2, numpy as np
from common import *
surface, planes, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); lo, hi = (float(v) for v in (sys.argv[4:6] if len(sys.argv) > 5 else (1.0, 1.7)))
info = json.loads((planes / 'planes.json').read_text()); up = np.array(info['floor_normal_up']); fd = info['floor_d']
mesh = o3d.io.read_triangle_mesh(str(surface / 'mesh.ply')); mesh.compute_triangle_normals()
o3d.utility.random.seed(0); s = mesh.sample_points_uniformly(800000, use_triangle_normal=True); P, N = np.asarray(s.points), np.asarray(s.normals)
h = P @ up + fd; sel = (h > lo) & (h < hi) & (np.abs(N @ up) < .5)
a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
poses = load_surface(surface); cams = np.array([q[:3, 3] for q in poses.values()])
c = np.median(cams, 0); xy = np.c_[(P[sel] - c) @ a1, (P[sel] - c) @ a2]; S = 700; span = 2 * float(np.percentile(np.abs(xy), 99)) + .5
px = ((xy / span + .5) * S).astype(int); ok = (px >= 0).all(1) & (px < S).all(1)
hue = ((np.degrees(np.arctan2(N[sel] @ a2, N[sel] @ a1)) % 360) / 2).astype(np.uint8)
hsv = np.zeros((S, S, 3), np.uint8); hsv[px[ok, 1], px[ok, 0]] = np.c_[hue[ok], np.full(ok.sum(), 220), np.full(ok.sum(), 255)]
img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR); img[hsv[..., 2] == 0] = (25, 20, 18)
cp = (((cams - c) @ np.c_[a1, a2]) / span + .5) * S
for p_, q_ in zip(cp[:-1], cp[1:]):
    if np.linalg.norm(p_ - q_) < 30: cv2.line(img, tuple(np.int32(p_)), tuple(np.int32(q_)), (200, 200, 200), 1)
bar = int(S / span); cv2.line(img, (12, S - 14), (12 + bar, S - 14), (255, 255, 255), 2); cv2.putText(img, '1 m', (16, S - 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
cv2.imwrite(str(out), label(img, f'{surface.name}: surfaces {lo}-{hi} m above floor, hue = facing direction, grey = camera path')); print(out)
