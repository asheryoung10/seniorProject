"""Measure a small vertical (row) misalignment between rectified left/right images and store a correction.

    python3 experiments/room_v2/row_offset_fit.py <stereo_export> <calibration dir> [--write] [--json]

If the rig was nudged slightly after calibration, matching left/right features no longer sit on the same row
(e.g. +1.1 px instead of ~0). Stereo matching only accepts pairs within ~1.5 px of the same row, so many
features are lost and tracking breaks. This fits  v_left - v_right = a + b*(u-320)/320 + c*(v-200)/200
to mutual SIFT matches from ~60 frames (robust refit) and, with --write, adds
    "rectified_right_row_fit": [a, b, c]
to <calibration dir>/stereo_calibration.json. with_offset.py then moves the rectified right image
by that many rows before any matching. Only the row direction is changed; depth (disparity) is not.
"""
import argparse, json
import cv2, numpy as np
from common import Path, open_session, frame_index


def matches(root, cal, samples=60):
    sift = cv2.SIFT_create(3000, contrastThreshold=.01); clahe = cv2.createCLAHE(3., (8, 8)); bf = cv2.BFMatcher()
    s = open_session(root, cal); idx = frame_index(s); ids = sorted(idx); rows = []
    for f in ids[::max(1, len(ids) // samples)]:
        l, r = s.read_pair(idx[f])
        kl, dl = sift.detectAndCompute(clahe.apply(l), None); kr, dr = sift.detectAndCompute(clahe.apply(r), None)
        if dl is None or dr is None:
            continue
        back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(dr, dl, 1)}
        for m in bf.knnMatch(dl, dr, 2):
            if len(m) == 2 and m[0].distance < .7 * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx:
                a, b = kl[m[0].queryIdx].pt, kr[m[0].trainIdx].pt
                if abs(a[1] - b[1]) < 6:
                    rows.append((a[0], a[1], a[1] - b[1]))
    return np.array(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('data', type=Path); p.add_argument('calibration', type=Path)
    p.add_argument('--write', action='store_true'); p.add_argument('--json', action='store_true')
    a = p.parse_args()
    path = a.calibration / 'stereo_calibration.json'; model = json.loads(path.read_text())
    if 'rectified_right_row_fit' in model:
        raise SystemExit(f'{path} already has rectified_right_row_fit; fit on a calibration without it')
    R = matches(a.data, a.calibration); u, v, dv = R.T
    A = np.c_[np.ones_like(u), (u - 320) / 320, (v - 200) / 200]; keep = np.ones(len(dv), bool)
    for _ in range(4):
        c, *_ = np.linalg.lstsq(A[keep], dv[keep], rcond=None); res = dv - A @ c
        keep = np.abs(res) < 3 * np.median(np.abs(res[keep])) + .2
    res = dv - A @ c
    out = dict(matches=int(len(dv)), fit=[round(float(x), 4) for x in c],
               before=dict(median_dv_px=float(np.median(dv)), median_abs_dv_px=float(np.median(np.abs(dv))), within_1p5=float(np.mean(np.abs(dv) < 1.5))),
               after=dict(median_abs_dv_px=float(np.median(np.abs(res))), within_1p5=float(np.mean(np.abs(res) < 1.5))))
    if a.write:
        model['rectified_right_row_fit'] = out['fit']
        model['row_fit_note'] = (f"v_left - v_right = a + b*(u-320)/320 + c*(v-200)/200 fitted on {len(dv)} matches of {a.data}; "
                                 'with_offset.py shifts the rectified right image by this many rows. Disparity is unchanged.')
        path.write_text(json.dumps(model, indent=2) + '\n')
    print(json.dumps(out) if a.json else json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
