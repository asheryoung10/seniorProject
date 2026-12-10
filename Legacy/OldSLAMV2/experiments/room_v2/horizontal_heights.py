"""Diagnostic: height (along the map vertical) of the floor/ceiling plane found in single frames, per frame.
A consistent map gives one floor height and one ceiling height for all frames."""
import sys, json, csv
import numpy as np
from common import *
from fuse_room import MATCHERS
from build_global_map import load_component
vo, cal = Path(sys.argv[1]), Path(sys.argv[2]); step = int(sys.argv[3]) if len(sys.argv) > 3 else 6
_, ids, P = load_component(vo / 'loop_closure/optimized_poses.csv', 0)
up = -P[:, :3, 1].mean(0); up /= np.linalg.norm(up)
s = open_session(BEDROOM, cal); idx = frame_index(s); st = Stereo(s, cal, max_depth=5, num_disp=112, **MATCHERS['A']); k = s.intrinsic
v, u = np.mgrid[0:400:3, 0:640:3]; rows = []
for f, pose in zip(ids[::step], P[::step]):
    Z = st.depth(*s.read_pair(idx[int(f)]))[v, u]; ok = np.isfinite(Z)
    if ok.sum() < 2000: continue
    pts = np.c_[(u[ok] - k[0, 2]) * Z[ok] / k[0, 0], (v[ok] - k[1, 2]) * Z[ok] / k[1, 1], Z[ok]] @ pose[:3, :3].T + pose[:3, 3]
    cl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)); cl.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(16))
    n = np.asarray(cl.normals); hz = np.abs(n @ up) > np.cos(np.radians(15))
    if hz.sum() < 1500: continue
    sub = cl.select_by_index(np.flatnonzero(hz)); model, inl = sub.segment_plane(.03, 3, 1500)
    nn = np.array(model[:3]); nn /= np.linalg.norm(nn)
    if len(inl) < 1500 or abs(nn @ up) < np.cos(np.radians(15)): continue
    hp = float(np.median(np.asarray(sub.points)[inl] @ up)); cam_h = float(pose[:3, 3] @ up)
    rows.append((int(f), 'ceiling' if hp > cam_h else 'floor', hp, cam_h, float(np.degrees(np.arccos(abs(nn @ up)))), len(inl)))
for r in rows: print(f'{r[0]:5d} {r[1]:8s} plane height {r[2]:+.2f}  camera {r[3]:+.2f}  tilt {r[4]:4.1f} deg  n {r[5]}')
fl = np.array([r[2] for r in rows if r[1] == 'floor']); ce = np.array([r[2] for r in rows if r[1] == 'ceiling'])
print('floor heights: median %.2f, IQR %.2f; ceiling heights: median %.2f, IQR %.2f; floor-to-ceiling %.2f m' % (np.median(fl), np.subtract(*np.percentile(fl, [75, 25])), np.median(ce), np.subtract(*np.percentile(ce, [75, 25])), np.median(ce) - np.median(fl)))
