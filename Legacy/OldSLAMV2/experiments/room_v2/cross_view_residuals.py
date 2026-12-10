"""Disparity disagreement between posed frames a few frames apart: r = d_j(observed) - d_j(predicted from frame i).
Binned by the image position of the point in both frames. A spatially varying disparity bias e(x, y) shows up as
r ~ e(x_j, y_j) - e(x_i, y_i); pose error does not depend on image position in this way."""
import sys, json
import numpy as np
from common import *
from build_global_map import load_component
cal = Path(sys.argv[1]); poses_dir = Path(sys.argv[2]); gap = int(sys.argv[3]); matcher = sys.argv[4] if len(sys.argv) > 4 else 'A'
from fuse_room import MATCHERS
_, ids, poses = load_component(poses_dir / 'loop_closure/optimized_poses.csv', None)
WHICH = sys.argv[5] if len(sys.argv) > 5 else 'room'
REC = {'room': ROOM, 'box': BOX, 'bed': BEDROOM}[WHICH]
s = open_session(REC, cal); idx = frame_index(s); st = Stereo(s, cal, num_disp=144 if REC == BOX else 80, **MATCHERS[matcher])
k = s.intrinsic; fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
sel = list(range(0, len(ids) - gap, 3 if len(ids) < 600 else 8)); cache = {}
def depth(n):
    if n not in cache: cache[n] = st.depth(*s.read_pair(idx[int(ids[n])]))
    return cache[n]
rows = []
for i in sel:
    j = i + gap
    if ids[j] - ids[i] != gap: continue  # stay inside one continuous tracking run
    di, dj = depth(i), depth(j)
    v, u = np.nonzero(np.isfinite(di)); v, u = v[::7], u[::7]; z = di[v, u]
    world = np.c_[(u - cx) * z / fx, (v - cy) * z / fy, z] @ poses[i][:3, :3].T + poses[i][:3, 3]
    cam = (world - poses[j][:3, 3]) @ poses[j][:3, :3]
    ok = cam[:, 2] > .3; uu = cam[:, 0] / cam[:, 2] * fx + cx; vv = cam[:, 1] / cam[:, 2] * fy + cy
    ok &= (uu >= 0) & (uu < 639) & (vv >= 0) & (vv < 399)
    obs = np.full(len(z), np.nan); obs[ok] = dj[np.rint(vv[ok]).astype(int), np.rint(uu[ok]).astype(int)]
    ok &= np.isfinite(obs)
    r = st.fb / obs[ok] - st.fb / cam[ok, 2]
    rows.append(np.c_[u[ok], v[ok], uu[ok], vv[ok], r, st.fb / z[ok], np.full(ok.sum(), ids[i])])
a = np.concatenate(rows); r = a[:, 4]; core = np.abs(r) < 6
np.save(OUT / 'diagnosis' / f'cross_view_{cal.name}_{matcher}_gap{gap}.npy' if REC == ROOM else f'cross_view_{WHICH}_{cal.name}_{matcher}_gap{gap}.npy', a.astype(np.float32))
print(f'{cal.name} matcher {matcher} gap {gap}: {len(a)} samples; |r| median {np.median(np.abs(r)):.2f} px, within 0.5 px {np.mean(np.abs(r) < .5):.0%}, within 1 px {np.mean(np.abs(r) < 1):.0%}, within 2 px {np.mean(np.abs(r) < 2):.0%}')
rel = np.abs(r) / a[:, 5]; print(f'   relative depth disagreement median {np.median(rel):.1%}; within 4% {np.mean(rel < .04):.0%}, within 8% {np.mean(rel < .08):.0%}')
print('   median r by x of the point in frame i (rows) and frame j (cols), 80-px bins, cells with >300 samples:')
b = lambda x: np.clip((x // 80).astype(int), 0, 7)
bi, bj = b(a[:, 0]), b(a[:, 2])
print('        ' + ''.join(f'{80*c:7d}' for c in range(8)))
for p in range(8):
    line = f'   {80*p:4d} '
    for q in range(8):
        m = core & (bi == p) & (bj == q); line += f'{np.median(r[m]):7.2f}' if m.sum() > 300 else '      .'
    print(line)
print('   median r by y-bin (frame i rows / frame j cols), 80-px bins:')
bi, bj = np.clip((a[:, 1] // 80).astype(int), 0, 4), np.clip((a[:, 3] // 80).astype(int), 0, 4)
for p in range(5):
    line = f'   {80*p:4d} '
    for q in range(5):
        m = core & (bi == p) & (bj == q); line += f'{np.median(r[m]):7.2f}' if m.sum() > 300 else '      .'
    print(line)
