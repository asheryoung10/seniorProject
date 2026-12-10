"""Bedroom: same-camera renders of several meshes plus top-down and oblique overviews.

    python3 experiments/room_v2/bed_views.py OUT_PREFIX "label=surface_dir[:calibration_dir]" ... [--frames=1,100,...]
A surface built with a different rectification (old bedroom results) needs its calibration dir so its
cameras are rotated into the new rectified frame."""
import sys, json
import cv2, numpy as np
from common import *
from compare_views import topdown
from make_figures_helpers import oblique

GAIN = 1.6; CAL = OUT.parent / 'bedroom_v2/calibration_field_bed'


def main():
    prefix = Path(sys.argv[1]); frames = [67, 232, 430, 496, 694, 826, 1057]; specs = []
    for arg in sys.argv[2:]:
        if arg.startswith('--frames='): frames = [int(v) for v in arg.split('=')[1].split(',')]
        else: specs.append(arg.split('=', 1))
    s = open_session(BEDROOM, CAL); idx = frame_index(s); clahe = cv2.createCLAHE(2., (8, 8))
    new_rect = np.array(json.loads((CAL / 'stereo_calibration.json').read_text())['R_rect_left'])
    loaded = []
    for name, spec in specs:
        folder, _, cal = spec.partition(':')
        mesh = o3d.io.read_triangle_mesh(str(Path(folder) / 'mesh.ply')); view = MeshView(mesh, GAIN); view.vertices = np.asarray(mesh.vertices)
        rot = np.eye(3)
        if cal:
            old = np.array(json.loads((Path(cal) / 'stereo_calibration.json').read_text())['R_rect_left']); rot = old @ new_rect.T
        poses = load_surface(folder)
        poses = {f: np.block([[p[:3, :3] @ rot, p[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]]) for f, p in poses.items()}
        loaded.append((name, view, poses))
    rows = []
    for f in frames:
        tiles = [label(clahe.apply(s.read_pair(idx[f])[0]), f'recording frame {f}')]
        for name, view, poses in loaded:
            near = min(poses, key=lambda i: abs(i - f))
            img = view.render(s.intrinsic, poses[near])[0] if abs(near - f) <= 15 else np.full((400, 640, 3), 40, np.uint8)
            tiles.append(label(img, name + ('' if near == f else f' (frame {near})' if abs(near - f) <= 15 else ': frame not in this map')))
        rows.append(cv2.hconcat(tiles))
    cv2.imwrite(str(prefix) + '_views.png', cv2.vconcat(rows))
    up_of = lambda p: (lambda u: u / np.linalg.norm(u))(-np.mean([q[:3, 1] for q in p.values()], axis=0))
    tops = [label(topdown(v, p, up=up_of(p)), n + ': top-down') for n, v, p in loaded]
    obls = [label(cv2.resize(oblique(v, p, up_of(p)), (560, 412)), n + ': oblique') for n, v, p in loaded]
    cv2.imwrite(str(prefix) + '_overview.png', cv2.vconcat([cv2.hconcat(tops), cv2.hconcat(obls)]))
    print(prefix)


if __name__ == '__main__':
    main()
