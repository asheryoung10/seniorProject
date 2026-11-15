import sys
import cv2, numpy as np
from common import *
root = {'room': ROOM, 'box': BOX, 'fixed': FIXED, 'again': BOX_AGAIN, 'bed': BEDROOM}[sys.argv[1]]
step = int(sys.argv[2])
s = open_session(root)
idx = frame_index(s)
clahe = cv2.createCLAHE(2., (8, 8))
tiles = []
for f in sorted(idx)[::step]:
    l, _ = s.read_pair(idx[f])
    tiles.append(label(cv2.resize(clahe.apply(l), (320, 200)), str(f)))
while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
sheet = cv2.vconcat([cv2.hconcat(tiles[i:i+6]) for i in range(0, len(tiles), 6)])
cv2.imwrite(str(OUT / 'diagnosis' / f'contact_{sys.argv[1]}.jpg'), sheet)
print(len(idx), sheet.shape)
