"""Small comparison of stereo matcher settings on the diagnosis frames (offset-corrected calibration).
Reports the fraction of each marked region that keeps depth after the left-right check and edge filter."""
import json
import cv2, numpy as np
from common import *
from diagnose_depth_loss_regions import FRAMES, REGIONS
import sys
CAL = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / 'calibration_field'
TAG = '' if len(sys.argv) < 3 else '_' + sys.argv[2]
VARIANTS = {
    'A old settings': dict(),
    'B 8-path, block 7': dict(mode='hh', block=7, uniqueness=5),
    'C blur 1.2, 8-path, block 9': dict(mode='hh', block=9, uniqueness=5, blur=1.2),
    'D half-res, 8-path, block 5': dict(mode='hh', block=5, uniqueness=5, scale=.5),
    'E half-res, blur 1, block 7': dict(mode='hh', block=7, uniqueness=5, scale=.5, blur=1.0),
}
s_old = open_session(ROOM); s = open_session(ROOM, CAL); idx = frame_index(s)
clahe = cv2.createCLAHE(2., (8, 8))
matchers = {n: Stereo(s, CAL, **c) for n, c in VARIANTS.items()}
old = Stereo(s_old, CAL_WIDE)
rows, report = [], {}
for frame, name in FRAMES.items():
    left = s.read_pair(idx[frame])[0]
    tiles = [label(clahe.apply(left), f'frame {frame}: {name}')]
    for n, m in {'old calibration + old settings': old, **matchers}.items():
        depth = m.depth(*(s_old if m is old else s).read_pair(idx[frame]))
        img = cv2.cvtColor(colorize_depth(depth, .5, 6.), cv2.COLOR_RGB2BGR)
        for rn, (x0, y0, x1, y1) in REGIONS[frame].items():
            sub = depth[y0:y1, x0:x1]; ok = m.valid[0][y0:y1, x0:x1]
            entry = dict(valid=float(np.isfinite(sub)[ok].mean()))
            report.setdefault(n, {})[f'{frame} {rn}'] = entry
            cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1)
            cv2.putText(img, f'{rn} {100*entry["valid"]:.0f}%', (x0 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(label(img, n))
    rows.append(cv2.hconcat(tiles))
cv2.imwrite(str(OUT / 'diagnosis' / f'matcher_variants{TAG}.png'), cv2.vconcat(rows))
(OUT / 'diagnosis' / f'matcher_variants{TAG}.json').write_text(json.dumps(dict(variants=VARIANTS, results=report), indent=2))
keys = list(next(iter(report.values())))
print(f'{"variant":34s}' + ''.join(f'{k:>16s}' for k in keys))
for n, r in report.items():
    print(f'{n:34s}' + ''.join(f'{100*r[k]["valid"]:15.0f}%' for k in keys))
