"""Zoomed crop of a rectified left frame with a labelled pixel grid, for marking corners."""
import sys
import cv2, numpy as np
from common import *
name, frame, x0, y0, x1, y1, zoom = sys.argv[1], *map(int, sys.argv[2:8])
root = {'room': ROOM, 'box': BOX, 'fixed': FIXED, 'again': BOX_AGAIN, 'bed': BEDROOM}[name]
s = open_session(root)
l, r = s.read_pair(frame_index(s)[frame])
img = cv2.createCLAHE(3., (8, 8)).apply(l)[y0:y1, x0:x1]
img = cv2.cvtColor(cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
step = 10 if zoom >= 4 else 20
for x in range((x0 // step + 1) * step, x1, step):
    cv2.line(img, ((x - x0) * zoom, 0), ((x - x0) * zoom, img.shape[0]), (0, 200, 255) if x % 50 == 0 else (90, 90, 0), 1)
    if x % 50 == 0 or zoom >= 4: cv2.putText(img, str(x), ((x - x0) * zoom + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 255), 1)
for y in range((y0 // step + 1) * step, y1, step):
    cv2.line(img, (0, (y - y0) * zoom), (img.shape[1], (y - y0) * zoom), (0, 200, 255) if y % 50 == 0 else (90, 90, 0), 1)
    if y % 50 == 0 or zoom >= 4: cv2.putText(img, str(y), (2, (y - y0) * zoom - 2), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 255), 1)
out = OUT / 'scale' / f'crop_{name}_{frame}.png'
cv2.imwrite(str(out), img); print(out, img.shape)
