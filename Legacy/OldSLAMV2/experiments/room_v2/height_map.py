"""Diagnostic: where do upward-facing surfaces sit in height? A flat floor gives one colour band; a bent
map shows a gradient across the floor. Writes <surface>/height_map.png (top view, colour = height)."""
import sys
import cv2, numpy as np
from common import *
from fit_room_planes import gravity_from_normals
folder = Path(sys.argv[1]); mesh = o3d.io.read_triangle_mesh(str(folder / 'mesh.ply')); poses = load_surface(folder)
cam_up = -np.mean([q[:3, 1] for q in poses.values()], axis=0); cam_up /= np.linalg.norm(cam_up)
up = gravity_from_normals(mesh, cam_up)
o3d.utility.random.seed(0); s = mesh.sample_points_uniformly(400000, use_triangle_normal=True)
P, N = np.asarray(s.points), np.asarray(s.normals)
a = np.cross(up, [0, 0, 1.]); a /= np.linalg.norm(a); b = np.cross(up, a)
h = P @ up; facing_up = N @ up > np.cos(np.radians(15))
cams = np.array([q[:3, 3] for q in poses.values()]); ch = np.median(cams @ up)
low = facing_up & (h < ch - .6)
print('angle camera-up vs normal-up %.1f deg' % np.degrees(np.arccos(cam_up @ up)))
print('upward-facing surface below cameras: height percentiles (m, rel. camera) 5/25/50/75/95:', np.round(np.percentile(h[low] - ch, [5, 25, 50, 75, 95]), 2))
hist, edges = np.histogram(h[low] - ch, bins=np.arange(-2.0, -.55, .05)); print('histogram from -2.0 m in 5 cm bins:', hist.tolist())
xy = np.c_[P @ a, P @ b]; lo = np.percentile(xy, 1, 0) - .3; span = float((np.percentile(xy, 99, 0) - lo + .3).max()); S = 560
img = np.full((S, S, 3), 25, np.uint8); px = ((xy - lo) / span * S).astype(int); ok = (px >= 0).all(1) & (px < S).all(1)
order = np.argsort(h)  # draw low first so the floor shows where nothing is above it
sel = order[(low & ok)[order]]
lo_h, hi_h = np.percentile(h[low] - ch, [5, 95])
val = np.clip(((h[sel] - ch) - lo_h) / max(hi_h - lo_h, 1e-3) * 255, 0, 255).astype(np.uint8)
img[px[sel, 1], px[sel, 0]] = cv2.applyColorMap(val[:, None], cv2.COLORMAP_TURBO)[:, 0]
cv2.putText(img, f'upward surfaces below cameras: blue {lo_h:.2f} m .. red {hi_h:.2f} m (rel. camera)', (8, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
cv2.imwrite(str(folder / 'height_map.png'), img)
