import json
import cv2, numpy as np
from common import *
from far_field import matches
import sys
CAL = Path(sys.argv[1]) if len(sys.argv) > 1 else CAL_WIDE
s = open_session(BOX, CAL); idx = frame_index(s); print('calibration:', CAL.name)
sift = cv2.SIFT_create(6000, contrastThreshold=.008); clahe = cv2.createCLAHE(3., (8, 8)); bf = cv2.BFMatcher()
rows = []
for f in list(range(40, 100, 2)) + list(range(236, 270, 2)) + list(range(340, 361, 2)):
    _, m = matches(s, idx[f], sift, clahe, bf)
    if len(m): rows += [(f, *r) for r in m if r[2] > -4 and abs(r[3]) <= 3 and r[1] < 60]
a = np.array(rows); np.save(OUT / 'scale' / f'far_field_points_{CAL.name}.npy', a)
print('wrong-sign matches', len(a), 'frames', len(set(a[:, 0])))
d = a[:, 3]
print('all: median %.2f  IQR %.2f..%.2f' % (np.median(d), *np.percentile(d, [25, 75])))
core = a[(d > -4) & (d < 16)]
print('x-binned (2<d<16):')
for lo in range(0, 640, 80):
    b = core[(core[:, 1] >= lo) & (core[:, 1] < lo + 80)]
    if len(b) > 5: print(f'  x {lo:3d}-{lo+80:3d} n={len(b):4d} median d={np.median(b[:,3]):5.2f}  IQR {np.percentile(b[:,3],25):.2f}..{np.percentile(b[:,3],75):.2f}  median dv={np.median(b[:,4]):+.2f}')
print('y-binned:')
for lo in range(0, 240, 40):
    b = core[(core[:, 2] >= lo) & (core[:, 2] < lo + 40)]
    if len(b) > 5: print(f'  y {lo:3d}-{lo+40:3d} n={len(b):4d} median d={np.median(b[:,3]):5.2f}  IQR {np.percentile(b[:,3],25):.2f}..{np.percentile(b[:,3],75):.2f}')
print('per-frame median:', {int(f): round(float(np.median(core[core[:, 0] == f, 3])), 1) for f in sorted(set(core[:, 0])) if (core[:, 0] == f).sum() > 15})
hist, edges = np.histogram(d, bins=np.arange(-4, 16.5, 1)); print('histogram -4..16 px:', hist.tolist())
