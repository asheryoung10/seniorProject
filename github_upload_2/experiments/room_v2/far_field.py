"""Signed disparity (u_left - u_right) of sparse SIFT matches. For this rig true values are
negative (-f*b/Z) and approach 0 for distant scenery, so a cluster at +c for objects seen
through the window measures a constant disparity offset independent of the baseline."""
import sys, json
import cv2, numpy as np
from common import *

def matches(s, i, sift, clahe, bf):
    l, r = s.read_pair(i)
    kl, dl = sift.detectAndCompute(clahe.apply(l), None)
    kr, dr = sift.detectAndCompute(clahe.apply(r), None)
    back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(dr, dl, 1)}
    out = []
    for m in bf.knnMatch(dl, dr, 2):
        if len(m) == 2 and m[0].distance < .7 * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx:
            a, b = kl[m[0].queryIdx].pt, kr[m[0].trainIdx].pt
            out.append((a[0], a[1], a[0] - b[0], a[1] - b[1]))
    return l, np.array(out)

if __name__ == '__main__':
    name = sys.argv[1]; frames = [int(v) for v in sys.argv[2].split(',')]
    s = open_session({'room': ROOM, 'box': BOX, 'fixed': FIXED}[name]); idx = frame_index(s)
    sift = cv2.SIFT_create(6000, contrastThreshold=.008); clahe = cv2.createCLAHE(3., (8, 8)); bf = cv2.BFMatcher()
    tiles = []
    for f in frames:
        l, m = matches(s, idx[f], sift, clahe, bf)
        m = m[np.abs(m[:, 3]) <= 2]
        print(f, len(m), 'signed disparity percentiles 50/90/97/99/max', np.round(np.percentile(m[:, 2], [50, 90, 97, 99, 100]), 1),
              'count >0:', int((m[:, 2] > 0).sum()), 'median of positives:', np.round(np.median(m[m[:, 2] > 0, 2]), 2) if (m[:, 2] > 0).any() else None)
        img = cv2.cvtColor(clahe.apply(l), cv2.COLOR_GRAY2BGR)
        for x, y, d, _ in m:
            col = (0, 0, 255) if d > 0 else ((0, 200, 255) if d > -8 else (0, 160, 0))
            cv2.circle(img, (int(x), int(y)), 2, col, -1)
            if d > -8: cv2.putText(img, f'{d:.0f}', (int(x) + 3, int(y) - 2), cv2.FONT_HERSHEY_SIMPLEX, .3, col, 1)
        tiles.append(label(img, f'{name} {f}: red = wrong-sign (d>0), yellow = -8<d<=0, green = normal'))
    cv2.imwrite(str(OUT / 'scale' / f'far_field_{name}.png'), cv2.vconcat([cv2.hconcat(tiles[i:i+2]) for i in range(0, len(tiles) - len(tiles) % 2, 2)]))
