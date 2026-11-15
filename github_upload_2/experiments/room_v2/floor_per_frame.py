"""Diagnostic: height of the lowest upward-facing surface (at least 0.4 m below the camera) each camera sees.
In a consistent map the floor height is the same everywhere; a trend along the trajectory means bending."""
import sys
import numpy as np
from common import *
from fit_room_planes import gravity_from_normals
folder = Path(sys.argv[1]); cal = Path(sys.argv[2]); step = int(sys.argv[3]) if len(sys.argv) > 3 else 10
mesh = o3d.io.read_triangle_mesh(str(folder / 'mesh.ply')); poses = load_surface(folder)
s = open_session(BEDROOM, cal)
cam_up = -np.mean([q[:3, 1] for q in poses.values()], axis=0); cam_up /= np.linalg.norm(cam_up); up = gravity_from_normals(mesh, cam_up)
scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
rows = []
for f in sorted(poses)[::step]:
    pose = poses[f]
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(s.intrinsic), o3d.core.Tensor(np.linalg.inv(pose)), 160, 100)
    r = rays.numpy().reshape(-1, 6)
    hit = scene.cast_rays(o3d.core.Tensor(r.astype(np.float32))); t = hit['t_hit'].numpy(); n = hit['primitive_normals'].numpy()
    ok = np.isfinite(t) & (np.abs(n @ up) > np.cos(np.radians(15)))
    ok &= ((r[:, :3] + r[:, 3:] * np.where(np.isfinite(t), t, 0)[:, None]) @ up) < pose[:3, 3] @ up - .4
    if ok.sum() < 40: continue
    pts = r[ok, :3] + r[ok, 3:] * t[ok, None]; h = pts @ up
    rows.append((f, float(pose[:3, 3] @ up), float(np.percentile(h, 10)), int(ok.sum())))
a = np.array(rows)
print('frame  camera_h  lowest_up_surface_h  (rel. to the first camera)')
for f, ch, fh, n in rows: print(f'{f:5d}  {ch - a[0,1]:+.2f}  {fh - a[0,1]:+.2f}  n={n}')
