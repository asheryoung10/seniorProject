"""Final figures: same-camera before/after, overview renders and the box scale check plot."""
import json, shutil
import cv2, numpy as np
from common import *
from compare_views import topdown
FINAL = OUT / 'final'; GAIN = 1.7
shutil.copy(OUT / 'fusion/F7_photo/mesh.ply', FINAL / 'measured_mesh.ply')
shutil.copy(OUT / 'fusion/F7_photo/summary.json', FINAL / 'measured_mesh_summary.json')
measured = o3d.io.read_triangle_mesh(str(FINAL / 'measured_mesh.ply'))
smooth = measured.filter_smooth_taubin(number_of_iterations=12); smooth.vertex_colors = measured.vertex_colors; smooth.compute_vertex_normals()
o3d.io.write_triangle_mesh(str(FINAL / 'measured_mesh_smooth.ply'), smooth)
planes = json.loads((FINAL / 'planes.json').read_text()); up = np.array(planes['up'])

def load(path, folder):
    mesh = o3d.io.read_triangle_mesh(str(path)); v = MeshView(mesh, GAIN); v.vertices = np.asarray(mesh.vertices); return v, load_surface(folder)
old = load(OLD / 'room_photo/mesh.ply', OLD / 'room_photo')
new = load(FINAL / 'measured_mesh.ply', FINAL); new_smooth = load(FINAL / 'measured_mesh_smooth.ply', FINAL)
structured = load(FINAL / 'room_structured.ply', FINAL)
s = open_session(ROOM, OUT / 'calibration_field'); idx = frame_index(s); clahe = cv2.createCLAHE(2., (8, 8))
s_old = open_session(ROOM, CAL_WIDE)
stereo = Stereo(s, OUT / 'calibration_field', mode='hh', block=7, uniqueness=5, scale=.5, blur=1.0); stereo_old = Stereo(s_old, CAL_WIDE)
dep = lambda d: cv2.cvtColor(colorize_depth(d, .5, 6.), cv2.COLOR_RGB2BGR)
rows = []
for f, what in [(40, 'patterned wall'), (112, 'sofa'), (205, 'floor + chair'), (261, 'blinds + box + floor'), (300, 'box + blinds + sofa arm')]:
    left = s.read_pair(idx[f])[0]
    tiles = [label(clahe.apply(left), f'recording frame {f}: {what}'),
             label(dep(stereo_old.depth(*s_old.read_pair(idx[f]))), 'depth before (old calibration/matcher)'),
             label(dep(stereo.depth(*s.read_pair(idx[f]))), 'depth after (bias field + matcher E)')]
    for name, (view, poses) in [('BEFORE: room_photo mesh', old), ('AFTER: measured mesh', new), ('AFTER: measured + plane layers', structured)]:
        near = min(poses, key=lambda i: abs(i - f)); tiles.append(label(view.render(s.intrinsic, poses[near])[0], name))
    rows.append(cv2.hconcat(tiles))
cv2.imwrite(str(FINAL / 'before_after_views.png'), cv2.vconcat(rows))

from make_figures_helpers import oblique
old_up = -np.mean([p[:3, 1] for p in old[1].values()], axis=0)
top = [label(cv2.resize(topdown(v, p, up=u), (560, 560)), n) for n, (v, p), u in
       [('BEFORE: top-down slice below camera height', old, old_up), ('AFTER measured: top-down', new, up), ('AFTER measured + plane layers: top-down', structured, up)]]
obl = [label(oblique(v, p, u), n) for n, (v, p), u in
       [('BEFORE: oblique', old, old_up), ('AFTER measured: oblique', new, up), ('AFTER measured + plane layers (blue/tan tint, red = gap fill)', structured, up)]]
top = cv2.hconcat(top); obl = cv2.hconcat(obl); w = max(top.shape[1], obl.shape[1])
pad = lambda im: cv2.copyMakeBorder(im, 0, 0, 0, w - im.shape[1], cv2.BORDER_CONSTANT, value=(26, 18, 14))
cv2.imwrite(str(FINAL / 'before_after_overview.png'), cv2.vconcat([pad(top), pad(obl)]))
cmp_rows = [cv2.hconcat([label(v.render(s.intrinsic, p[min(p, key=lambda i: abs(i - f))])[0], n) for n, (v, p) in [(f'raw TSDF mesh, frame {f}', new), ('Taubin-smoothed copy', new_smooth)]]) for f in (112, 300)]
cv2.imwrite(str(FINAL / 'smooth_vs_raw.png'), cv2.vconcat(cmp_rows))

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
before = json.loads((OUT / 'scale/box_scale_fit_room_wide.json').read_text()); after = json.loads((OUT / 'scale/box_scale_fit_calibration_field.json').read_text())
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
fb = 56.44
for data, c, name in [(before, '#c0392b', 'existing calibration'), (after, '#1f77b4', 'with disparity bias field')]:
    z = [fb / x['disparity_px'] for x in data['cases']]; r = [x['ratio_as_calibrated'] for x in data['cases']]
    ax.scatter(z, r, color=c, s=34, label=name, zorder=3)
ax.axhline(1, color='k', lw=.8); ax.set_xlabel('distance reported by the calibration (m)'); ax.set_ylabel('measured box edge / tape-measured edge')
ax.set_title('Known box edges (18.5 x 19 in) seen in three recordings'); ax.grid(alpha=.3); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / 'scale/box_scale_before_after.png')
print('figures written')
