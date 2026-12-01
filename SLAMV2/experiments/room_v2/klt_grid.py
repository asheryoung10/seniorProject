"""Opt-in change to the KLT front end (src/klt_frontend.py stays unchanged): find corners per image cell.

cv2.goodFeaturesToTrack keeps corners above a quality threshold relative to the STRONGEST corner in the
image, so one high-contrast thing (a checkerboard on a monitor, a lamp) leaves faint wall/ceiling texture
with no corners, and tracking breaks when the camera turns to that texture. Here a 4 x 6 grid of cells each
gets its own corners (up to 120 per cell, quality 1 % of that cell's strongest), plus the original global set.
On the asherRoomCeilingFloor break frames this gave 30-100 % more stereo points and PnP inliers.
Enabled with  with_offset.py --klt-grid <script> ...
"""
import cv2
import numpy as np

import klt_frontend


def prepare(self, left, right, cells=(4, 6), per_cell=120):
    left, right = self.clahe.apply(left), self.clahe.apply(right)
    h, w = left.shape; found = []
    g = cv2.goodFeaturesToTrack(left, self.max_corners, .005, 7)
    if g is not None:
        found.append(g.reshape(-1, 2))
    for i in range(cells[0]):
        for j in range(cells[1]):
            mask = np.zeros_like(left); mask[h * i // cells[0]:h * (i + 1) // cells[0], w * j // cells[1]:w * (j + 1) // cells[1]] = 255
            c = cv2.goodFeaturesToTrack(left, per_cell, .01, 7, mask=mask)
            if c is not None:
                found.append(c.reshape(-1, 2))
    corners = np.empty((0, 2), np.float32)
    if found:
        corners = np.vstack(found).astype(np.float32)
        keep = np.unique(np.round(corners / 3).astype(int), axis=0, return_index=True)[1]  # drop near-duplicates
        corners = corners[np.sort(keep)]
    return dict(image=left, corners=corners, points=self.stereo(left, right, corners))


def patch():
    klt_frontend.KltFrontEnd.prepare = prepare
