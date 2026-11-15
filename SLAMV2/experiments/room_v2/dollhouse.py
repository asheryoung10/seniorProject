"""Dollhouse renders: the measured mesh with everything above the cut height removed, seen obliquely from
four sides, plus a top-down plan. Up is the measured floor normal from fit_room_planes.py (planes.json).

    python3 experiments/room_v2/dollhouse.py STRUCTURE_DIR OUT.png [--layers measured|structured] [--title TEXT]"""
import argparse, json
import cv2, numpy as np
from common import *


def look(eye, target, up):
    z = target - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    pose = np.eye(4); pose[:3, :3] = np.c_[x, y, z]; pose[:3, 3] = eye; return pose


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('structure', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--layers', default='structured', choices=['measured', 'structured']); p.add_argument('--title', default='')
    p.add_argument('--gain', type=float, default=1.6); p.add_argument('--size', type=int, default=640)
    a = p.parse_args()
    info = json.loads((a.structure / 'planes.json').read_text()); up = np.array(info['floor_normal_up']); fd = info['floor_d']
    mesh = o3d.io.read_triangle_mesh(str(a.structure / 'measured_cutaway.ply'))
    if a.layers == 'structured':
        for name in ('planes_supported.ply', 'planes_gap_filled.ply'):
            layer = o3d.io.read_triangle_mesh(str(a.structure / name))
            if not layer.has_triangles(): continue
            # keep the same cut for plane layers (no ceiling)
            h = np.asarray(layer.vertices)[np.asarray(layer.triangles)].mean(1) @ up + fd
            layer.remove_triangles_by_mask(h > info['cutaway_height_m']); layer.remove_unreferenced_vertices(); mesh += layer
    view = MeshView(mesh, a.gain); v = np.asarray(mesh.vertices)
    centre = np.median(v, 0); centre -= (centre @ up + fd) * up  # on the floor
    a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
    xy = np.c_[(v - centre) @ a1, (v - centre) @ a2]; r = float(np.percentile(np.linalg.norm(xy, axis=1), 95))
    S = a.size; k = np.array([[.95 * S, 0, S / 2], [0, .95 * S, S / 2], [0, 0, 1]])
    tiles = []
    for ang in (45, 135, 225, 315):
        d = np.cos(np.radians(ang)) * a1 + np.sin(np.radians(ang)) * a2
        eye = centre + 1.9 * r * d + 2.1 * r * up
        tiles.append(label(view.render(k, look(eye, centre + .4 * up, up), (S, S))[0], f'{a.title} oblique {ang} deg'))
    # orthographic plan: rays straight down
    span = 2.3 * r; g = (np.arange(S) + .5) / S - .5; gx, gy = np.meshgrid(g * span, g * span)
    top = centre + 3.0 * up
    origins = top + gx[..., None] * a1 + gy[..., None] * a2
    rays = np.concatenate([origins, np.broadcast_to(-up, origins.shape)], -1).astype(np.float32)
    hit = view.scene.cast_rays(o3d.core.Tensor(rays)); t = hit['t_hit'].numpy(); ok = np.isfinite(t)
    prim = np.where(ok, hit['primitive_ids'].numpy(), 0).astype(np.int64); tri = view.tri[prim]; uv = hit['primitive_uvs'].numpy()
    col = view.col[tri[..., 0]] * (1 - uv[..., :1] - uv[..., 1:]) + view.col[tri[..., 1]] * uv[..., :1] + view.col[tri[..., 2]] * uv[..., 1:]
    n = np.abs(hit['primitive_normals'].numpy() @ up)
    plan = (255 * np.clip(col * a.gain * (.5 + .5 * n[..., None]), 0, 1)).astype(np.uint8)[..., ::-1].copy(); plan[~ok] = (26, 18, 14)
    bar = int(S / span); cv2.line(plan, (12, S - 14), (12 + bar, S - 14), (255, 255, 255), 2)
    cv2.putText(plan, '1 m', (16, S - 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(label(plan, f'{a.title} plan (ceiling removed)'))
    tiles.append(np.full_like(tiles[0], 20))
    cv2.imwrite(str(a.out), cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:])])); print(a.out)


if __name__ == '__main__':
    main()
