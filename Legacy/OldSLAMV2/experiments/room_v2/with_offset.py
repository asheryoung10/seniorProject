"""Run an unmodified src/ script with the calibration's measured disparity offset applied.

    python3 experiments/room_v2/with_offset.py src/run_room_surface.py --data-root ... --calibration-dir CAL ...

If CAL/stereo_calibration.json has `rectified_right_shift_px`, every rectified right image read
through ExportPlaybackSession is shifted by that many pixels (dense_depth.shift_right_image)
before any matching. If it also names a `rectified_right_shift_field` (.npy, px, indexed by
rectified-left position), the shift varies smoothly over the image instead. Without either key
the script runs exactly as before."""
import json, runpy, sys
from pathlib import Path

_P = Path(__file__).resolve().parents[2]
SRC = next((d for d in [_P / 'src', *sorted(_P.glob('*src'))] if (d / 'export_session.py').is_file()), _P / 'src')  # 'src' or a renamed copy
sys.path.insert(0, str(SRC))
import export_session  # noqa: E402
from dense_depth import shift_right_image  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

NOMINAL_DISPARITY_PX = 20.0  # the field is indexed by left position; right position = left + |d|


def right_image_corrector(calibration_dir):
    """Function that moves rectified-right content so that u_left - u_right is the true signed disparity."""
    directory = Path(calibration_dir).expanduser().resolve()
    model = json.loads((directory / 'stereo_calibration.json').read_text())
    constant = float(model.get('rectified_right_shift_px', 0.0))
    row_fit = model.get('rectified_right_row_fit')  # optional, from row_offset_fit.py: v_left - v_right = a + b*u' + c*v'
    if 'rectified_right_shift_field' not in model and row_fit is None:
        return lambda right: shift_right_image(right, constant)
    w, h = model['image_size']
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if 'rectified_right_shift_field' in model:
        shift = np.load(directory / model['rectified_right_shift_field']).astype(np.float32)
        # content at right column x_r belongs to left column x_r - |d_measured|; after the move it sits at x_r + c
        left_x = np.clip(xx - constant - NOMINAL_DISPARITY_PX, 0, w - 1)
        c = cv2.remap(shift, left_x, yy, cv2.INTER_LINEAR)
    else:
        c = np.full_like(xx, constant)
    rows = yy.copy()
    if row_fit is not None:
        a, b, cv_ = row_fit
        rows = yy - (a + b * (xx - 320) / 320 + cv_ * (yy - 200) / 200)  # right content at row v - dv moves to row v
    return lambda right: cv2.remap(right, xx - c, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


_init, _read = export_session.ExportPlaybackSession.__init__, export_session.ExportPlaybackSession.read_pair


def init(self, root, calibration_dir, *args, **kwargs):
    self.correct_right = right_image_corrector(calibration_dir)
    _init(self, root, calibration_dir, *args, **kwargs)


def read_pair(self, index):
    left, right = _read(self, index)
    return left, self.correct_right(right)


export_session.ExportPlaybackSession.__init__ = init
export_session.ExportPlaybackSession.read_pair = read_pair

if __name__ == '__main__':
    if sys.argv[1] == '--klt-grid':  # opt-in: corners per image cell (klt_grid.py)
        sys.argv.pop(1); sys.path.insert(0, str(Path(__file__).resolve().parent))
        import klt_grid; klt_grid.patch()
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script)] + sys.argv[2:]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name='__main__')
