"""Count survivors at each VO stage of ExportPlaybackSession for chosen frames.

    python3 src/diagnose_stereo_export.py \
        --data-root "/Users/kyuwonhwang/Downloads/stereo_export 2" \
        --calibration-dir results/friend_rectify --frames 1 500 1000 1500 1980

Stages mirror export_session.triangulate_matches and motion_to exactly; the
final 3D count is checked against triangulate_matches itself.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from export_session import ExportPlaybackSession, triangulate_matches
from features import match_orb
from odometry import estimate_motion


def stage_counts(session, index):
    left, right = session.read_pair(index)
    following, _ = session.read_pair(index + 1)
    kl, dl = features = session.detect(left)
    kr, dr = right_features = session.detect(right)
    following_features = session.detect(following)
    mutual = match_orb(dl, dr, 3000)
    close = [m for m in mutual if m.distance <= 50]
    dv = np.array([kl[m.queryIdx].pt[1] - kr[m.trainIdx].pt[1] for m in close])
    epipolar = [m for m, d in zip(close, dv) if abs(d) <= 1.5]
    points = triangulate_matches(features, right_features, session.pl, session.pr)
    temporal = [m for m in match_orb(dl, following_features[1], 3000) if m.distance <= 50]
    paired = [m for m in temporal if m.queryIdx in points]
    result = dict(frame_file=session.pairs[index][1].name, orb_left=len(kl), orb_right=len(kr),
                  orb_next_left=len(following_features[0]), stereo_mutual=len(mutual),
                  stereo_hamming_le_50=len(close),
                  stereo_median_dv_px=float(np.median(dv)) if len(dv) else None,
                  stereo_median_abs_dv_px=float(np.median(np.abs(dv))) if len(dv) else None,
                  stereo_abs_dv_le_1_5=len(epipolar), stereo_valid_3d=len(points),
                  temporal_hamming_le_50=len(temporal), temporal_with_3d=len(paired),
                  pnp_inliers=None, pnp_status='not run: need 20 3D-2D matches')
    if len(paired) >= 20:
        try:
            _, mask, errors = estimate_motion([points[m.queryIdx] for m in paired],
                                              [following_features[0][m.trainIdx].pt for m in paired],
                                              session.intrinsic)
            result.update(pnp_inliers=int(mask.sum()),
                          pnp_inlier_ratio=float(mask.mean()),
                          pnp_median_error_px=float(np.median(errors[mask])),
                          pnp_status='ok' if mask.sum() >= 20 and mask.mean() >= .4 else
                                     'rejected: need 20 inliers and 40%')
        except (RuntimeError, ValueError) as error:
            result['pnp_status'] = f'failed: {error}'
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--frames', type=int, nargs='+', default=[1, 500, 1000, 1500, 1980],
                        help='1-based file numbers; each is paired with the next file')
    parser.add_argument('--output')
    parser.add_argument('--default-orb', action='store_true', help='OpenCV default FAST threshold, no CLAHE')
    args = parser.parse_args()
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    low_light_features=not args.default_orb)
    numbers = {int(p[1].stem): i for i, p in enumerate(session.pairs)}
    rows = [stage_counts(session, numbers[n]) for n in args.frames]
    keys = ['frame_file', 'orb_left', 'orb_right', 'stereo_hamming_le_50', 'stereo_median_abs_dv_px',
            'stereo_abs_dv_le_1_5', 'stereo_valid_3d', 'temporal_hamming_le_50', 'temporal_with_3d',
            'pnp_inliers', 'pnp_status']
    print(' | '.join(keys))
    for row in rows:
        print(' | '.join(f'{row[k]:.2f}' if isinstance(row[k], float) else str(row[k]) for k in keys))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(dict(
            recording=str(session.root), calibration=str(Path(args.calibration_dir).resolve()),
            feature_front_end=session.detect.name, rows=rows),
            indent=2))


if __name__ == '__main__':
    main()
