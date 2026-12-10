"""Single-frame depth on plain-wall bedroom frames for matcher E, F (quarter res) and G (quarter res, larger block)."""
import cv2, numpy as np
from common import *
from fuse_room import MATCHERS
cal = OUT.parent / 'bedroom_v2/calibration_field_bed'; s = open_session(BEDROOM, cal); idx = frame_index(s); clahe = cv2.createCLAHE(2., (8, 8))
ms = {k: Stereo(s, cal, max_depth=5, num_disp=112, **MATCHERS[k]) for k in 'EFG'}
rows = []
for f in (199, 232, 760, 793, 826, 1123):
    l, r = s.read_pair(idx[f]); tiles = [label(clahe.apply(l), f'frame {f}')]
    for k, m in ms.items():
        d = m.depth(l, r); valid = np.isfinite(d)[m.valid[0]].mean()
        tiles.append(label(cv2.cvtColor(colorize_depth(d, .5, 5.), cv2.COLOR_RGB2BGR), f'matcher {k}: {valid:.0%} valid'))
    rows.append(cv2.hconcat(tiles))
cv2.imwrite(str(OUT.parent / 'bedroom_v2/plain_wall_matchers.png'), cv2.vconcat(rows)); print('ok')
