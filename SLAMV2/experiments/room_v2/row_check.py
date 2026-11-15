"""Vertical (row) mismatch of mutual SIFT matches between rectified left/right images, per calibration.
A usable rectification has a median |dv| below ~1 px. Also reports the share of wrong-sign disparities."""
import sys, json
import cv2, numpy as np
from common import *
NAMES = {'room': ROOM, 'box': BOX, 'fixed': FIXED, 'again': BOX_AGAIN, 'bed': BEDROOM}
root = NAMES.get(sys.argv[1], Path(sys.argv[1]))
cals = [Path(c) for c in sys.argv[2:] if not c.startswith('--')]
sift = cv2.SIFT_create(3000, contrastThreshold=.01); clahe = cv2.createCLAHE(3., (8, 8)); bf = cv2.BFMatcher()
for cal in cals:
    s = open_session(root, cal); idx = frame_index(s); ids = sorted(idx)
    dv, du = [], []
    for f in ids[::max(1, len(ids) // 30)]:
        l, r = s.read_pair(idx[f])
        kl, dl = sift.detectAndCompute(clahe.apply(l), None); kr, dr = sift.detectAndCompute(clahe.apply(r), None)
        if dl is None or dr is None: continue
        back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(dr, dl, 1)}
        for m in bf.knnMatch(dl, dr, 2):
            if len(m) == 2 and m[0].distance < .7 * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx:
                a, b = kl[m[0].queryIdx].pt, kr[m[0].trainIdx].pt
                if abs(a[1] - b[1]) < 25: dv.append(a[1] - b[1]); du.append(a[0] - b[0])
    dv, du = np.array(dv), np.array(du)
    if '--json' in sys.argv:
        import json as _j; print(_j.dumps(dict(matches=int(len(dv)), median_abs_dv_px=float(np.median(np.abs(dv))), within_1p5=float(np.mean(np.abs(dv) < 1.5)), wrong_sign=float(np.mean(du > 0))))); continue
    print(f'{cal.name:28s} matches {len(dv):6d}  median dv {np.median(dv):+.2f}  median |dv| {np.median(np.abs(dv)):.2f}  within 1.5 px {np.mean(np.abs(dv) < 1.5):.0%}  wrong-sign disparity {np.mean(du > 0):.1%}')
