"""Same viewpoints, three representations: TSDF mesh, TSDF points, multi-frame stereo points.
Points are drawn as 2 px squares with a z-buffer (nearest wins). Views: recording cameras and two
virtual inside views (not recording viewpoints)."""
import sys
import cv2, numpy as np
from common import *
from fit_room_planes import gravity_from_normals

B = OUT.parent / 'bedroom_v2'; F = B / 'final'; GAIN = 1.6


def render_points(P, C, k, pose, size=(640, 400), radius=1):
    W, H = size; c = (P - pose[:3, 3]) @ pose[:3, :3]; ok = c[:, 2] > .15
    c, col = c[ok], C[ok]; u = np.rint(c[:, 0] / c[:, 2] * k[0, 0] + k[0, 2]).astype(int); v = np.rint(c[:, 1] / c[:, 2] * k[1, 1] + k[1, 2]).astype(int)
    img = np.full((H, W, 3), (26, 18, 14), np.uint8); depth = np.full((H, W), np.inf)
    order = np.argsort(-c[:, 2])  # far first, near overwrites
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            uu, vv = u[order] + du, v[order] + dv; ins = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            img[vv[ins], uu[ins]] = (255 * np.clip(col[order][ins] * GAIN, 0, 1)).astype(np.uint8)[:, ::-1]
    return img


mesh = o3d.io.read_triangle_mesh(str(F / 'mesh.ply')); view = MeshView(mesh, GAIN)
tsdf = o3d.io.read_point_cloud(str(B / 'fusion/R10_level4/cloud.ply')); dense = o3d.io.read_point_cloud(str(F / 'measured_points.ply'))
sets = [('TSDF mesh (surface)', None), (f'TSDF points ({len(tsdf.points):,})', tsdf), (f'multi-frame stereo points ({len(dense.points):,})', dense)]
s = open_session(BEDROOM, B / 'calibration_field_bed'); idx = frame_index(s); poses = load_surface(F); k = s.intrinsic; clahe = cv2.createCLAHE(2., (8, 8))
cam_up = -np.mean([q[:3, 1] for q in poses.values()], 0); cam_up /= np.linalg.norm(cam_up); up = gravity_from_normals(mesh, cam_up)
centre = np.median(np.array([q[:3, 3] for q in poses.values()]), 0); a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
views = []
for f in (232, 430, 694, 1123):
    near = min(poses, key=lambda i: abs(i - f)); views.append((f'recording frame {f}', poses[near], k, (640, 400), clahe.apply(s.read_pair(idx[f])[0])))
kv = np.array([[640 / 2 / np.tan(np.radians(50)), 0, 320], [0, 640 / 2 / np.tan(np.radians(50)), 200], [0, 0, 1]])
for ang in (90, 270):
    d = np.cos(np.radians(ang)) * a1 + np.sin(np.radians(ang)) * a2; z = d * np.cos(np.radians(15)) - up * np.sin(np.radians(15))
    x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x); pose = np.eye(4); pose[:3, :3] = np.c_[x, y, z]; pose[:3, 3] = centre
    views.append((f'virtual view {ang} deg (no photo)', pose, kv, (640, 400), None))
rows = []
for title, pose, kk, size, photo in views:
    tiles = [label(photo if photo is not None else np.full((400, 640), 30, np.uint8), title)]
    for name, cloud in sets:
        img = view.render(kk, pose, size)[0] if cloud is None else render_points(np.asarray(cloud.points), np.asarray(cloud.colors), kk, pose, size)
        tiles.append(label(img, name))
    rows.append(cv2.hconcat(tiles))
out = F / 'points_vs_mesh.png'; cv2.imwrite(str(out), cv2.vconcat(rows)); print(out)
