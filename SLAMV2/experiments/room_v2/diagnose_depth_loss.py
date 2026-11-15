"""Where do sofa / floor / plain-wall pixels disappear?  For representative frames, split the
rectified image into: no stereo match, outside the depth range, removed by the left-right check,
removed by the edge filter, valid single-frame depth but no fused surface, and fused surface.
Uses the stored room_wide_coarse mesh/poses and its exact depth settings (no re-fusion)."""
import json, sys
import cv2, numpy as np
from common import *
FRAMES = {112: 'sofa', 133: 'plain wall + door', 205: 'floor + chair', 261: 'box + blinds + floor'}
REGIONS = {  # rough rectangles x0, y0, x1, y1 in the rectified left image
    112: {'sofa': (40, 120, 520, 330)}, 133: {'plain wall': (60, 20, 520, 230)},
    205: {'floor': (60, 150, 420, 330)}, 261: {'floor': (60, 240, 520, 330), 'blinds': (160, 40, 520, 200)}}
COLOURS = {'no stereo match': (60, 60, 200), 'outside depth range': (0, 140, 255), 'left-right check': (0, 215, 255),
           'edge filter': (200, 120, 200), 'depth ok, not in mesh': (255, 160, 60), 'in fused mesh': (90, 190, 90)}
surface = OLD / 'room_wide_coarse'
s = open_session(ROOM); idx = frame_index(s)
st = Stereo(s, CAL_WIDE)  # BASE = settings used for room_wide_coarse
poses = load_surface(surface); view = MeshView(surface / 'mesh.ply')
clahe = cv2.createCLAHE(2., (8, 8)); rows, report = [], {}
for frame, name in FRAMES.items():
    left, right = s.read_pair(idx[frame]); g = st.stages(left, right)
    render, mesh_depth = view.render(s.intrinsic, poses[frame])
    ok = {k: np.isfinite(v) for k, v in g.items()}
    in_mesh = np.isfinite(mesh_depth)
    cat = np.full(left.shape, -1)
    usable = st.valid[0].copy(); usable[:, 640 - st.cfg['num_disp']:] = False  # SGBM cannot match the last num_disp columns
    cat[usable] = 0
    cat[usable & ok['raw']] = 1; cat[usable & ok['range']] = 2; cat[usable & ok['lr']] = 3
    cat[usable & ok['final']] = 4; cat[usable & in_mesh] = 5
    names = list(COLOURS)
    overlay = np.zeros((*left.shape, 3), np.uint8)
    for i, n in enumerate(names): overlay[cat == i] = COLOURS[n]
    overlay = cv2.addWeighted(overlay, .75, cv2.cvtColor(clahe.apply(left), cv2.COLOR_GRAY2BGR), .25, 0)
    report[frame] = dict(scene=name, pose_available=True, whole_frame={n: float((cat == i).sum() / usable.sum()) for i, n in enumerate(names)})
    for rn, (x0, y0, x1, y1) in REGIONS[frame].items():
        sub = cat[y0:y1, x0:x1]; sub = sub[sub >= 0]
        report[frame][rn] = {n: float((sub == i).mean()) for i, n in enumerate(names)}
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 255), 1)
        cv2.putText(overlay, rn, (x0 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    dep = lambda d: cv2.cvtColor(colorize_depth(d, .5, 6.), cv2.COLOR_RGB2BGR)
    rows.append(cv2.hconcat([label(clahe.apply(left), f'frame {frame}: {name}'), label(dep(g['raw']), 'SGBM match (old calibration)'),
                             label(dep(g['final']), 'depth given to fusion'), label(overlay, 'where pixels are lost'),
                             label(render, 'existing mesh, same camera')]))
legend = np.full((34, rows[0].shape[1], 3), 20, np.uint8); x = 10
for n, c in COLOURS.items():
    cv2.rectangle(legend, (x, 9), (x + 18, 25), c, -1); cv2.putText(legend, n, (x + 24, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (235, 235, 235), 1, cv2.LINE_AA); x += 60 + 10 * len(n)
cv2.imwrite(str(OUT / 'diagnosis' / 'depth_loss_stages.png'), cv2.vconcat(rows + [legend]))
all_ids = sorted(idx); posed = set(poses)
gaps, run = [], []
for f in all_ids:
    if f not in posed: run.append(f)
    elif run: gaps.append((run[0], run[-1])); run = []
report['frames_without_pose'] = dict(count=len(all_ids) - len(posed), ranges=gaps)
(OUT / 'diagnosis' / 'depth_loss_stages.json').write_text(json.dumps(report, indent=2))
for f, r in report.items():
    if f == 'frames_without_pose': print(f, r); continue
    print(f, r['scene'])
    for k, v in r.items():
        if isinstance(v, dict): print(f'   {k:12s}', '  '.join(f'{n}: {100*x:4.1f}%' for n, x in v.items()))
