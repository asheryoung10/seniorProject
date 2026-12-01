"""Same viewpoints: photo | TSDF mesh (4 cm marching cubes) | multi-frame points | marching cubes from the points.

    python3 experiments/room_v2/mc_compare.py results/bedroom_v2/marching_cubes/points_mc_mesh.ply OUT.png [frames...]
"""
import sys
import cv2, numpy as np
from common import *
from fit_room_planes import gravity_from_normals

B = OUT.parent / 'bedroom_v2'; F = B / 'final'; GAIN = 1.6


def render_points(P, C, k, pose, size=(640, 400), radius=1):
    W, H = size; c = (P - pose[:3, 3]) @ pose[:3, :3]; ok = c[:, 2] > .15
    c, col = c[ok], C[ok]; u = np.rint(c[:, 0] / c[:, 2] * k[0, 0] + k[0, 2]).astype(int); v = np.rint(c[:, 1] / c[:, 2] * k[1, 1] + k[1, 2]).astype(int)
    img = np.full((H, W, 3), (26, 18, 14), np.uint8); order = np.argsort(-c[:, 2])
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            uu, vv = u[order] + du, v[order] + dv; ins = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            img[vv[ins], uu[ins]] = (255 * np.clip(col[order][ins] * GAIN, 0, 1)).astype(np.uint8)[:, ::-1]
    return img


mc_path, out = Path(sys.argv[1]), Path(sys.argv[2]); frames = [int(f) for f in sys.argv[3:]] or [232, 430, 694, 1123]
tsdf_mesh = o3d.io.read_triangle_mesh(str(F / 'mesh.ply')); tsdf_view = MeshView(tsdf_mesh, GAIN)
mc_mesh = o3d.io.read_triangle_mesh(str(mc_path)); mc_view = MeshView(mc_mesh, GAIN)
dense = o3d.io.read_point_cloud(str(F / 'measured_points.ply')); P, C = np.asarray(dense.points), np.asarray(dense.colors)
s = open_session(BEDROOM, B / 'calibration_field_bed'); idx = frame_index(s); poses = load_surface(F); k = s.intrinsic; clahe = cv2.createCLAHE(2., (8, 8))
cam_up = -np.mean([q[:3, 1] for q in poses.values()], 0); cam_up /= np.linalg.norm(cam_up); up = gravity_from_normals(tsdf_mesh, cam_up)
centre = np.median(np.array([q[:3, 3] for q in poses.values()]), 0); a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
views = []
for f in frames:
    near = min(poses, key=lambda i: abs(i - f)); views.append((f'recording frame {f}', poses[near], k, clahe.apply(s.read_pair(idx[f])[0])))
kv = np.array([[640 / 2 / np.tan(np.radians(50)), 0, 320], [0, 640 / 2 / np.tan(np.radians(50)), 200], [0, 0, 1]])
for ang in (90, 270):
    d = np.cos(np.radians(ang)) * a1 + np.sin(np.radians(ang)) * a2; z = d * np.cos(np.radians(15)) - up * np.sin(np.radians(15))
    x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x); pose = np.eye(4); pose[:3, :3] = np.c_[x, y, z]; pose[:3, 3] = centre
    views.append((f'virtual view {ang} deg (no photo)', pose, kv, None))
rows = []
for title, pose, kk, photo in views:
    rows.append(cv2.hconcat([label(photo if photo is not None else np.full((400, 640), 30, np.uint8), title),
                             label(tsdf_view.render(kk, pose, (640, 400))[0], 'BEFORE: TSDF mesh, 4 cm'),
                             label(render_points(P, C, kk, pose), f'points ({len(P):,})'),
                             label(mc_view.render(kk, pose, (640, 400))[0], f'marching cubes on points ({mc_path.parent.name})')]))
cv2.imwrite(str(out), cv2.vconcat(rows)); print(out)
