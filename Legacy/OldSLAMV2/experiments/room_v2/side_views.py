"""Diagnostic: orthographic side elevations (looking horizontally along two perpendicular directions),
surfaces coloured by how horizontal they are (yellow = faces up/down, blue = vertical). Up = mean camera up."""
import sys
import cv2, numpy as np
from common import *
folder = Path(sys.argv[1]); out = Path(sys.argv[2])
mesh = o3d.io.read_triangle_mesh(str(folder / 'mesh.ply')); mesh.compute_triangle_normals(); poses = load_surface(folder)
up = -np.mean([q[:3, 1] for q in poses.values()], axis=0); up /= np.linalg.norm(up)
o3d.utility.random.seed(0); s = mesh.sample_points_uniformly(500000, use_triangle_normal=True); P, N = np.asarray(s.points), np.asarray(s.normals)
c = np.median(np.array([q[:3, 3] for q in poses.values()]), 0); a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
tiles = []
for name, horiz, depth_axis in (('looking along a2', a1, a2), ('looking along a1', a2, a1)):
    x = (P - c) @ horiz; y = (P - c) @ up; z = (P - c) @ depth_axis
    W, H, span = 700, 400, 7.0; px = ((x / span + .5) * W).astype(int); py = (H / 2 - y / span * W).astype(int)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    img = np.full((H, W, 3), 25, np.uint8); hz = np.abs(N @ up)
    col = np.c_[255 * (1 - hz), 200 * hz, 255 * hz].astype(np.uint8)  # BGR: blue vertical, yellow-ish horizontal
    order = np.argsort(-z[ok]); img[py[ok][order], px[ok][order]] = col[ok][order]
    for gy in range(-3, 3):
        yy = int(H / 2 - gy / span * W); cv2.line(img, (0, yy), (W, yy), (70, 70, 70), 1); cv2.putText(img, f'{gy:+d} m', (4, yy - 3), cv2.FONT_HERSHEY_SIMPLEX, .35, (160, 160, 160), 1)
    tiles.append(label(img, f'{folder.name}: side elevation {name} (0 = median camera height)'))
cv2.imwrite(str(out), cv2.vconcat(tiles)); print(out)
