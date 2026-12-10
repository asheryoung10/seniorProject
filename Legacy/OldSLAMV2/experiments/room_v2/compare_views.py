"""Same-camera comparison: recording frame, single-frame depth, and each fused mesh rendered from that
frame's own estimated pose; plus a top-down slice (surfaces below the camera path, seen from above).

    python3 experiments/room_v2/compare_views.py OUT.png label=surface_dir [label=surface_dir ...] [--frames 112,205,261,335]
"""
import sys
import cv2, numpy as np
from common import *


def up_vector(poses, up=None):
    if up is not None:
        return np.asarray(up, float)
    up = -np.mean([p[:3, 1] for p in poses.values()], axis=0)
    return up / np.linalg.norm(up)


def topdown(view, poses, size=560, margin=.4, up=None):
    """Orthographic view along gravity (approximated by the mean camera up), starting 0.25 m above the cameras."""
    up = up_vector(poses, up); centres = np.array([p[:3, 3] for p in poses.values()])
    a = np.cross(up, [0, 0, 1.]); a /= np.linalg.norm(a); b = np.cross(up, a)
    verts = view.vertices
    lo = np.percentile(verts @ np.c_[a, b], 1, axis=0) - margin; hi = np.percentile(verts @ np.c_[a, b], 99, axis=0) + margin
    span = float(max(hi - lo)); mid = (lo + hi) / 2
    g = (np.arange(size) + .5) / size - .5
    gx, gy = np.meshgrid(g * span + mid[0], g * span + mid[1])
    top = float(np.percentile(centres @ up, 90)) + .25
    origins = gx[..., None] * a + gy[..., None] * b + top * up
    rays = np.concatenate([origins, np.broadcast_to(-up, origins.shape)], -1).astype(np.float32)
    hit = view.scene.cast_rays(o3d.core.Tensor(rays)); t = hit['t_hit'].numpy(); ok = np.isfinite(t)
    prim = np.where(ok, hit['primitive_ids'].numpy(), 0).astype(np.int64); tri = view.tri[prim]
    uv = hit['primitive_uvs'].numpy()
    col = view.col[tri[..., 0]] * (1 - uv[..., :1] - uv[..., 1:]) + view.col[tri[..., 1]] * uv[..., :1] + view.col[tri[..., 2]] * uv[..., 1:]
    n = np.abs(hit['primitive_normals'].numpy() @ up)
    img = (255 * np.clip(col * view.gain * (.5 + .5 * n[..., None]), 0, 1)).astype(np.uint8)[..., ::-1].copy(); img[~ok] = (26, 18, 14)
    px = ((centres @ np.c_[a, b] - mid) / span + .5) * size
    for p, q in zip(px[:-1], px[1:]):
        if np.linalg.norm(p - q) < 40: cv2.line(img, tuple(np.int32(p)), tuple(np.int32(q)), (60, 60, 230), 1, cv2.LINE_AA)
    bar = int(size / span); cv2.line(img, (12, size - 14), (12 + bar, size - 14), (255, 255, 255), 2)
    cv2.putText(img, '1 m', (16, size - 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    out = Path(sys.argv[1]); frames = [112, 205, 261, 335]; surfaces = []
    for arg in sys.argv[2:]:
        if arg.startswith('--frames'): frames = [int(v) for v in arg.split('=')[1].split(',')]
        else: surfaces.append(arg.split('=', 1))
    s = open_session(ROOM, OUT / 'calibration_field'); idx = frame_index(s); clahe = cv2.createCLAHE(2., (8, 8))
    stereo = Stereo(s, OUT / 'calibration_field', mode='hh', block=7, uniqueness=5, scale=.5, blur=1.0)
    loaded = []
    for name, folder in surfaces:
        mesh = o3d.io.read_triangle_mesh(str(Path(folder) / 'mesh.ply'))
        view = MeshView(mesh); view.vertices = np.asarray(mesh.vertices)
        loaded.append((name, view, load_surface(folder)))
    rows = []
    for f in frames:
        left, right = s.read_pair(idx[f])
        tiles = [label(clahe.apply(left), f'recording frame {f}'),
                 label(cv2.cvtColor(colorize_depth(stereo.depth(left, right), .5, 6.), cv2.COLOR_RGB2BGR), 'single-frame depth (corrected, matcher E)')]
        for name, view, poses in loaded:
            nearest = min(poses, key=lambda i: abs(i - f))
            tiles.append(label(view.render(s.intrinsic, poses[nearest])[0], name + ('' if nearest == f else f' (pose of frame {nearest})')))
        rows.append(cv2.hconcat(tiles))
    cv2.imwrite(str(out), cv2.vconcat(rows))
    tops = [label(topdown(view, poses), name + ': top-down, red = camera path') for name, view, poses in loaded]
    cv2.imwrite(str(out.with_name(out.stem + '_topdown.png')), cv2.hconcat(tops))
    print(out)


if __name__ == '__main__':
    main()
