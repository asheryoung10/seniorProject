"""Copy the wide room calibration and record a measured constant disparity offset.

The matrices are unchanged. `rectified_right_shift_px` is applied by with_offset.py, which
shifts the rectified right image so that u_left - u_right equals the true signed disparity.
Evidence for the value: results/ninja_room_scan_v2/scale/ (box edges, far field, motion fit)."""
import json, sys
from common import *
offset = float(sys.argv[1]) if len(sys.argv) > 1 else 7.4
model = json.loads((CAL_WIDE / 'stereo_calibration.json').read_text())
model['rectified_right_shift_px'] = offset
model['status'] = 'scene_refined_extrinsics_plus_measured_disparity_offset_not_independently_validated'
model['offset_note'] = ('Constant offset fitted to known box edges at 0.9-3.3 m in three recordings; '
                        'validated only for x 205-554 px, y 5-250 px of the rectified left image.')
out = OUT / 'calibration_offset'; out.mkdir(parents=True, exist_ok=True)
(out / 'stereo_calibration.json').write_text(json.dumps(model, indent=2) + '\n'); print(out, offset)
