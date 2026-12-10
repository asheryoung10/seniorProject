"""Plan views of raw-depth voxels in height bands (floor, mid-wall, ceiling); diagnostic."""
import sys, json
import cv2, numpy as np
from common import *
box = Path(sys.argv[1]); planes = Path(sys.argv[2]); mf = int(sys.argv[3]) if len(sys.argv) > 3 else 3
z = np.load(box / 'raw_voxels.npz'); P = (z['keys'] + .5) * float(z['voxel']); C = z['counts']; keep = C >= mf; P, C = P[keep], C[keep]
info = json.loads((planes / 'planes.json').read_text()); up = np.array(info['floor_normal_up']); fd = info['floor_d']
rb = json.loads((box / 'room_box.json').read_text()); ex, ey, c = np.array(rb['axes']['x']), np.array(rb['axes']['y']), np.array(rb['centre'])
ceil = rb['ceiling_height_m']; h = P @ up + fd; xy = np.c_[(P - c) @ ex, (P - c) @ ey]; S = 420; span = 7.0
tiles = []
for lo, hi, name in ((-.1, .1, 'floor band'), (.3, .9, 'low furniture'), (1.0, 2.0, 'walls 1-2 m'), (ceil - .25, ceil + .25, f'ceiling band ({ceil:.2f} m)')):
    m = (h > lo) & (h < hi); img = np.zeros((S, S), np.float32)
    px = ((xy[m] / span + .5) * S).astype(int); ok = (px >= 0).all(1) & (px < S).all(1)
    np.add.at(img, (S - 1 - px[ok, 1], px[ok, 0]), C[m][ok]); img = np.log1p(img); img = (255 * img / max(img.max(), 1e-6)).astype(np.uint8)
    o = cv2.applyColorMap(img, cv2.COLORMAP_BONE); o[img == 0] = (25, 20, 18)
    for g in range(-3, 4):
        x = int((g / span + .5) * S); cv2.line(o, (x, 0), (x, S), (60, 60, 60), 1); cv2.line(o, (0, S - 1 - x), (S, S - 1 - x), (60, 60, 60), 1)
    tiles.append(label(o, f'{name}, >= {mf} frames (grid 1 m)'))
cv2.imwrite(str(box / f'height_bands_m{mf}.png'), cv2.hconcat(tiles)); print('ok')
