"""Box orbit: recording frame, previous box_surface mesh and the new meshes from the same camera.
The previous mesh used a different rectification, so its camera is rotated into the new rectified
frame (same optical centre, same viewing direction) before rendering."""
import json, sys
import cv2, numpy as np
from common import *
BOXDIR = OUT / 'box'; GAIN = 1.5
frames = [int(v) for v in sys.argv[1].split(',')] if len(sys.argv) > 1 else [133, 181, 229, 253]
s = open_session(BOX, BOXDIR / 'calibration_field_box'); idx = frame_index(s); clahe = cv2.createCLAHE(2., (8, 8))
old_model = json.loads((OLD / 'box_calibration/stereo_calibration.json').read_text()); new_model = json.loads((BOXDIR / 'calibration_field_box/stereo_calibration.json').read_text())
rot = np.array(old_model['R_rect_left']) @ np.array(new_model['R_rect_left']).T
surfaces = [('BEFORE: box_surface', OLD / 'box_surface', True), ('AFTER: full-res matcher (B1)', BOXDIR / 'B1_photo', False), ('AFTER: half-res matcher (B2)', BOXDIR / 'B2_photo', False)]
loaded = [(n, MeshView(o3d.io.read_triangle_mesh(str(f / 'mesh.ply')), GAIN), load_surface(f), o) for n, f, o in surfaces]
rows = []
for f in frames:
    tiles = [label(clahe.apply(s.read_pair(idx[f])[0]), f'recording frame {f}')]
    for name, view, poses, is_old in loaded:
        near = min(poses, key=lambda i: abs(i - f)); pose = poses[near].copy()
        if is_old: pose[:3, :3] = pose[:3, :3] @ rot
        tiles.append(label(view.render(s.intrinsic, pose)[0], name + ('' if near == f else f' (pose of frame {near})')))
    rows.append(cv2.hconcat(tiles))
cv2.imwrite(str(BOXDIR / 'before_after_box.png'), cv2.vconcat(rows)); print('written')
