"""Fixed-distance take: averaged SGBM disparity, box-face disparity, and flatness of the
blinds/floor in disparity space (a constant offset keeps planes planar; an x-dependent one bows them)."""
import json
import cv2, numpy as np
from common import *
from dense_depth import DenseStereo, rectified_valid_mask
import sys
CAL = Path(sys.argv[1]) if len(sys.argv) > 1 else CAL_WIDE
s = open_session(FIXED, CAL); idx = frame_index(s); print('calibration:', CAL.name)
st = DenseStereo(s.pl, s.pr, rectified_valid_mask(*s.maps[0], s.size), num_disparities=96, max_depth_m=20)
stack = []
for f in range(40, 100, 3):
    l, r = s.read_pair(idx[f]); stack.append(st.disparity_magnitude(l, r))
stack = np.array(stack)
n = np.isfinite(stack).sum(0)
disp = np.where(n >= 12, np.nanmedian(stack, 0), np.nan)
np.save(OUT / 'scale' / f'fixed_median_disparity_{CAL.name}.npy', disp)
print('valid fraction', np.isfinite(disp).mean())
box = disp[20:140, 360:495]
print('box face |d| median %.2f  IQR %.2f..%.2f' % (np.nanmedian(box), *np.nanpercentile(box, [25, 75])))
def plane(mask, name):
    v, u = np.nonzero(mask & np.isfinite(disp)); d = disp[v, u]
    A = np.c_[u, v, np.ones(len(u))]; w = np.ones(len(u))
    for _ in range(20):
        co = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]; res = d - A @ co
        sc = 1.4826 * np.median(np.abs(res)) + 1e-6; w = np.sqrt(np.minimum(1, 1.5 * sc / np.maximum(np.abs(res), 1e-9)))
    print(f'{name}: n={len(u)} plane d = {co[0]:+.4f} u {co[1]:+.4f} v {co[2]:+.2f}; robust sigma {sc:.2f} px')
    for lo in range(0, 640, 80):
        m = (u >= lo) & (u < lo + 80) & (np.abs(res) < 4 * sc)
        if m.sum() > 200: print(f'   x {lo:3d}-{lo+80:3d} n={m.sum():6d} mean residual {res[m].mean():+.3f} px')
    return co
blinds = np.zeros(disp.shape, bool); blinds[5:150, :] = True; blinds[:, 335:520] = False
floor = np.zeros(disp.shape, bool); floor[262:330, :] = True; floor[:, 250:520] = False
plane(blinds, 'blinds wall'); plane(floor, 'floor')
vis = cv2.applyColorMap(np.nan_to_num(np.clip(disp / 60 * 255, 0, 255)).astype(np.uint8), cv2.COLORMAP_TURBO); vis[~np.isfinite(disp)] = 0
cv2.imwrite(str(OUT / 'scale' / f'fixed_median_disparity_{CAL.name}.png'), vis)
