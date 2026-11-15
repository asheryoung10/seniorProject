"""Stationary take: tape says 67.5 in (1.7145 m) from camera to the box front and 18.5 in (0.4699 m) width.
Fits the front-face plane in 3D and reports its distance from the left camera centre and the bottom-edge width."""
import json
import numpy as np
from common import *
from dense_depth import DenseStereo, rectified_valid_mask
out = dict(reference=dict(camera_to_front_m=1.7145, width_m=.4699), estimates=[])
for cal in (CAL_WIDE, OUT / 'calibration_offset', OUT / 'calibration_field'):
    s = open_session(FIXED, cal); idx = frame_index(s)
    st = DenseStereo(s.pl, s.pr, rectified_valid_mask(*s.maps[0], s.size), num_disparities=96, max_depth_m=20)
    with np.errstate(all='ignore'): depth = np.nanmedian([st.depth(*s.read_pair(idx[f])) for f in range(50, 71, 4)], 0)
    f, cx, cy = s.pl[0, 0], s.pl[0, 2], s.pl[1, 2]
    v, u = np.mgrid[12:140, 362:492]; z = depth[v, u]; ok = np.isfinite(z)
    P = np.c_[(u[ok] - cx) * z[ok] / f, (v[ok] - cy) * z[ok] / f, z[ok]]
    c = P.mean(0); n = np.linalg.svd(P - c)[2][2]; dist = abs(c @ n)
    corner = lambda px: (lambda ray: ray * (c @ n) / (ray @ n))(np.array([(px[0] - cx) / f, (px[1] - cy) / f, 1.]))
    width = float(np.linalg.norm(corner((351, 148)) - corner((501, 146))))
    out['estimates'].append(dict(calibration=cal.name, plane_distance_m=float(dist), bottom_edge_width_m=width,
                                 distance_ratio=float(dist / 1.7145), width_ratio=float(width / .4699), plane_rms_m=float(np.sqrt(np.mean(((P - c) @ n) ** 2)))))
    print(out['estimates'][-1])
out['note'] = 'Tape origin on the camera body is not documented (lens front vs board), so a few cm of the distance difference is not attributable.'
(OUT / 'scale' / 'box_scale_check_v2.json').write_text(json.dumps(out, indent=2) + '\n')
