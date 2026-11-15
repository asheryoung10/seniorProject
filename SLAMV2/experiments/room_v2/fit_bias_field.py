"""Fit a smooth disparity-bias field e(x, y) (px, rectified-left coordinates) from cross-view residuals
r = e(x_j, y_j) - e(x_i, y_i) saved by cross_view_residuals.py, then write a calibration whose
`rectified_right_shift_field` removes it together with the constant offset.

The field has no constant term (cross-view agreement cannot see one); the constant is anchored so that
the total correction equals the box-edge offset (7.4 px) at the image position where it was measured.
Half of the source frames are held out to check that the fit generalises."""
import json, sys
import numpy as np, cv2
from common import *

TERMS = [(1, 0), (2, 0), (3, 0), (4, 0), (0, 1), (0, 2), (1, 1), (2, 1), (1, 2)]
ANCHOR = (420.0, 120.0)  # centre of the box faces used for the 7.4 px constant


def basis(x, y):
    xn, yn = (np.asarray(x, float) - 320) / 320, (np.asarray(y, float) - 200) / 200
    return np.stack([xn ** p * yn ** q for p, q in TERMS], -1)


def field(coef, x, y):
    return basis(x, y) @ coef


if __name__ == '__main__':
    a = np.load(sys.argv[1]).astype(np.float64); constant = float(sys.argv[2]); out = Path(sys.argv[3])
    a = a[np.abs(a[:, 4]) < 8]
    train = (a[:, 6] // 3) % 2 == 0
    A = basis(a[:, 2], a[:, 3]) - basis(a[:, 0], a[:, 1]); r = a[:, 4]
    w = np.ones(train.sum())
    for _ in range(25):
        coef = np.linalg.lstsq(A[train] * w[:, None], r[train] * w, rcond=None)[0]
        res = r[train] - A[train] @ coef; sc = 1.4826 * np.median(np.abs(res)) + 1e-6
        w = np.sqrt(np.minimum(1, 1.5 * sc / np.maximum(np.abs(res), 1e-9)))
    stat = lambda v: dict(median_abs_px=float(np.median(np.abs(v))), within_0p5=float(np.mean(np.abs(v) < .5)), within_1=float(np.mean(np.abs(v) < 1)))
    report = dict(samples=int(len(a)), terms=TERMS, coefficients=coef.tolist(), anchor_px=ANCHOR, constant_px=constant,
                  train_before=stat(r[train]), train_after=stat(r[train] - A[train] @ coef),
                  heldout_before=stat(r[~train]), heldout_after=stat(r[~train] - A[~train] @ coef))
    xs = np.arange(40, 600, 80)
    report['field_along_x_at_y120'] = {int(x): float(field(coef, x, 120) - field(coef, *ANCHOR)) for x in xs}
    report['field_along_y_at_x320'] = {int(y): float(field(coef, 320, y) - field(coef, *ANCHOR)) for y in range(20, 340, 60)}
    print(json.dumps(report, indent=1))
    # total shift of rectified-right content, as a function of left-image position: c(x, y) = constant - (e - e_anchor)
    yy, xx = np.mgrid[0:400, 0:640]
    shift = constant - (field(coef, xx, yy) - field(coef, *ANCHOR))
    model = json.loads((CAL_WIDE / 'stereo_calibration.json').read_text())
    model['rectified_right_shift_px'] = constant
    model['rectified_right_shift_field'] = 'right_shift_field.npy'
    model['status'] = 'scene_refined_extrinsics_plus_empirical_disparity_bias_field_not_independently_validated'
    model['offset_note'] = ('Shift of rectified-right content (px) by rectified-left position: constant from known box edges, '
                            'smooth x/y variation from cross-view depth agreement in the room recording. Empirical patch, not a lens model.')
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'right_shift_field.npy', shift.astype(np.float32))
    (out / 'stereo_calibration.json').write_text(json.dumps(model, indent=2) + '\n')
    (out / 'bias_field_fit.json').write_text(json.dumps(report, indent=2) + '\n')
    vis = cv2.applyColorMap(np.clip((shift - 2) / 10 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    for x in range(40, 640, 120):
        for y in range(40, 400, 80): cv2.putText(vis, f'{shift[y, x]:.1f}', (x - 14, y + 4), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / 'right_shift_field.png'), label(vis, 'disparity correction (px) by rectified-left position'))
