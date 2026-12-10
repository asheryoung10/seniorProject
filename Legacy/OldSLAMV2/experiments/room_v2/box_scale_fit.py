"""Known box edges (18.5 in wide, 19 in tall) seen at several distances in three recordings.
3D edge length L = || k*b*f/(|d1|+c) * ray1 - k*b*f/(|d2|+c) * ray2 ||, with |d| from a robust
disparity-plane fit on the face.  k = baseline scale, c = disparity offset (px).  A baseline
error makes L/L_true constant with distance; an offset makes it grow with distance."""
import json
import cv2, numpy as np
from common import *
from dense_depth import DenseStereo, rectified_valid_mask
W, H = 18.5 * .0254, 19 * .0254
CASES = [  # recording, frame, quad TL TR BR BL (rectified-left px), edges (i, j, length) over quad indices
    ('room', 241, [(370, 66), (447, 64), (447, 141), (371, 142)], [(0, 1, W), (3, 2, W), (0, 3, H), (1, 2, H)]),
    ('box', 49, [(343, 58), (478, 57), (479, 188), (346, 190)], [(0, 1, W), (0, 3, H), (1, 2, H)]),
    ('fixed', 60, [(351, 5), (501, 5), (501, 146), (351, 148)], [(3, 2, W)]),
    ('room', 325, [(205, 249), (378, 243), (376, 330), (208, 340)], [(0, 1, W)]),
    ('box', 97, [(278, 152), (554, 153), (552, 320), (280, 320)], [(0, 1, W)]),
]
import sys
CAL = Path(sys.argv[1]) if len(sys.argv) > 1 else CAL_WIDE
TAG = CAL.name
print('calibration:', TAG)
sessions = {}
def face_disparity(name, frame, quad):
    if name not in sessions:
        s = open_session({'room': ROOM, 'box': BOX, 'fixed': FIXED}[name], CAL)
        sessions[name] = (s, frame_index(s), DenseStereo(s.pl, s.pr, rectified_valid_mask(*s.maps[0], s.size), num_disparities=128, max_depth_m=30))
    s, idx, st = sessions[name]
    stack = [st.disparity_magnitude(*s.read_pair(idx[f])) for f in (frame - 1, frame, frame + 1) if f in idx]
    with np.errstate(all='ignore'): disp = np.nanmedian(np.array(stack), 0)
    q = np.float32(quad); centre = q.mean(0)
    mask = np.zeros(disp.shape, np.uint8); cv2.fillPoly(mask, [np.int32(centre + .82 * (q - centre))], 1)
    v, u = np.nonzero(mask & np.isfinite(disp)); d = disp[v, u]
    A = np.c_[u, v, np.ones(len(u))]; w = np.ones(len(u))
    for _ in range(20):
        co = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]; res = d - A @ co
        sc = 1.4826 * np.median(np.abs(res)) + 1e-6; w = np.sqrt(np.minimum(1, 1.5 * sc / np.maximum(np.abs(res), 1e-9)))
    return co, float(np.median(d)), sc, len(d) / max(mask.sum(), 1), s
obs = []  # (label, ray1, ray2, d1, d2, true length, fb)
for name, frame, quad, edges in CASES:
    co, med, sc, cover, s = face_disparity(name, frame, quad)
    f, cx, cy, fb = s.pl[0, 0], s.pl[0, 2], s.pl[1, 2], abs(s.pr[0, 3])
    print(f'{name} {frame}: face |d| median {med:.2f} px, plane sigma {sc:.2f}, valid {cover:.0%}, depth as calibrated {fb/med:.2f} m')
    for i, j, length in edges:
        p, q = quad[i], quad[j]
        obs.append((f'{name}{frame}:{"W" if length == W else "H"}', np.array([(p[0]-cx)/f, (p[1]-cy)/f, 1.]), np.array([(q[0]-cx)/f, (q[1]-cy)/f, 1.]),
                    co @ [p[0], p[1], 1], co @ [q[0], q[1], 1], length, fb, np.hypot(p[0]-q[0], p[1]-q[1])))
def lengths(k, c, o=obs):
    return np.array([np.linalg.norm(k*fb/(d1+c)*r1 - k*fb/(d2+c)*r2) for _, r1, r2, d1, d2, _, fb, _ in o])
true = np.array([o[5] for o in obs])
def fit(o, mode):
    best = None
    t = np.array([x[5] for x in o])
    for c in (np.arange(-4, 14.01, .05) if mode != 'k' else [0.]):
        L = lengths(1., c, o)
        k = 1. if mode == 'c' else float(np.exp(np.mean(np.log(t / L))))
        err = np.sqrt(np.mean(np.log(k * L / t) ** 2))
        if best is None or err < best[2]: best = (k, float(c), float(err))
    return best
print('\nedge                 px   |d|     L/L_true as calibrated')
for o, L in zip(obs, lengths(1, 0)): print(f'  {o[0]:14s} {o[7]:6.0f} {(o[3]+o[4])/2:6.2f}   {L/o[5]:.3f}')
res = {m: fit(obs, m) for m in ('k', 'c', 'kc')}
for m, (k, c, e) in res.items(): print(f'model {m:2s}: baseline scale k={k:.3f}  offset c={c:+.2f} px  rms log-ratio error {e:.4f}')
rng = np.random.default_rng(0); boots = {m: [] for m in res}
for _ in range(300):  # corner marking uncertainty (1.5 px) + resampling of edges
    pick = rng.integers(0, len(obs), len(obs)); o2 = []
    for i in pick:
        lab, r1, r2, d1, d2, t, fb, px = obs[i]; f = 534.94
        o2.append((lab, r1 + np.r_[rng.normal(0, 1.5, 2) / f, 0], r2 + np.r_[rng.normal(0, 1.5, 2) / f, 0], d1 + rng.normal(0, .25), d2 + rng.normal(0, .25), t, fb, px))
    for m in res: boots[m].append(fit(o2, m))
out = dict(after_offset_only=[float(v) for v in lengths(1, res['c'][1]) / np.array([o[5] for o in obs])], cases=[dict(edge=o[0], pixels=float(o[7]), disparity_px=float((o[3]+o[4])/2), ratio_as_calibrated=float(L/o[5])) for o, L in zip(obs, lengths(1, 0))], models={})
for m in res:
    b = np.array(boots[m]); ci = lambda col: [float(v) for v in np.percentile(b[:, col], [2.5, 97.5])]
    out['models'][m] = dict(k=res[m][0], c_px=res[m][1], rms_log_error=res[m][2], k_ci95=ci(0), c_ci95=ci(1))
    print(f'  bootstrap {m}: k {ci(0)}  c {ci(1)}')
k, c, _ = res['c']; true = np.array([o[5] for o in obs]); print('\nafter offset-only correction: ', np.round(lengths(1, c) / true, 3))
(OUT / 'scale' / f'box_scale_fit_{TAG}.json').write_text(json.dumps(out, indent=2))
