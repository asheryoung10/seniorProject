"""Estimate a constant rectified disparity offset from a moving recording (no target needed).

For pairs (frame i, frame i+k) of the left camera, monocular two-view geometry gives
inverse depth up to one unknown scale per pair. Rectified stereo disparity should be

    d = u_left - u_right = c + s_i * (1 / Z_mono)

with c = 0 for a correct calibration. c is shared by all pairs, s_i is free per pair.
A non-zero c (relative yaw or principal-point error) biases every metric depth.

    python3 src/check_disparity_offset.py --data-root DIR --calibration-dir CAL \
        [--confirm-camera-setup] --output CAL/disparity_offset.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from export_session import ExportPlaybackSession


def fit_shared_offset(groups):
    """Robust (Huber IRLS) fit of d = c + s_g * inverse_depth. groups: list of (N, 2) [d, inv_z]."""
    count = sum(len(g) for g in groups)
    design = np.zeros((count, 1 + len(groups)))
    observed = np.zeros(count)
    row = 0
    for index, group in enumerate(groups):
        rows = slice(row, row + len(group))
        design[rows, 0] = 1
        design[rows, 1 + index] = group[:, 1]
        observed[rows] = group[:, 0]
        row += len(group)
    weights = np.ones(count)
    for _ in range(30):
        coefficients = np.linalg.lstsq(design * weights[:, None], observed * weights, rcond=None)[0]
        residual = observed - design @ coefficients
        scale = 1.4826 * np.median(np.abs(residual)) + 1e-9
        weights = np.sqrt(np.minimum(1, 1.5 * scale / np.maximum(np.abs(residual), 1e-12)))
    return float(coefficients[0]), coefficients[1:], float(scale)


def bootstrap(groups, repeats, seed=0):
    rng = np.random.default_rng(seed)
    values = [fit_shared_offset([groups[i] for i in rng.integers(0, len(groups), len(groups))])[0]
              for _ in range(repeats)]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


class Matcher:
    def __init__(self):
        self.clahe = cv2.createCLAHE(3.0, (8, 8))
        self.sift = cv2.SIFT_create(4000, contrastThreshold=0.01)
        self.matcher = cv2.BFMatcher()

    def features(self, image):
        return self.sift.detectAndCompute(self.clahe.apply(image), None)

    def mutual(self, da, db):
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            return []
        back = {m[0].queryIdx: m[0].trainIdx for m in self.matcher.knnMatch(db, da, 1)}
        return [m[0] for m in self.matcher.knnMatch(da, db, 2) if len(m) == 2 and
                m[0].distance < .75 * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx]


def group_for(session, matcher, index, horizons, row_tolerance=1.5, min_parallax_deg=1.5):
    left, right = session.read_pair(index)
    kl, dl = matcher.features(left)
    kr, dr = matcher.features(right)
    disparity = {m.queryIdx: kl[m.queryIdx].pt[0] - kr[m.trainIdx].pt[0] for m in matcher.mutual(dl, dr)
                 if abs(kl[m.queryIdx].pt[1] - kr[m.trainIdx].pt[1]) <= row_tolerance}
    intrinsic, best = session.intrinsic, None
    for k in horizons:
        if index + k > session.end:
            break
        kn, dn = matcher.features(session.read_pair(index + k)[0])
        temporal = matcher.mutual(dl, dn)
        if len(temporal) < 40:
            continue
        a = np.float64([kl[m.queryIdx].pt for m in temporal])
        b = np.float64([kn[m.trainIdx].pt for m in temporal])
        essential, mask = cv2.findEssentialMat(a, b, intrinsic, cv2.RANSAC, .999, .7)
        if essential is None or essential.shape != (3, 3):
            continue
        _, rotation, translation, _ = cv2.recoverPose(essential, a, b, intrinsic, mask=mask.copy())
        h = cv2.triangulatePoints(intrinsic @ np.eye(3, 4), intrinsic @ np.c_[rotation, translation], a.T, b.T)
        points = (h[:3] / h[3]).T
        centre = -rotation.T @ translation.ravel()
        rays = points / np.linalg.norm(points, axis=1, keepdims=True)
        other = points - centre
        other /= np.linalg.norm(other, axis=1, keepdims=True)
        parallax = np.degrees(np.arccos(np.clip(np.sum(rays * other, 1), -1, 1)))
        valid = ((mask.ravel() > 0) & (points[:, 2] > 0) &
                 ((points @ rotation.T + translation.ravel())[:, 2] > 0) & (parallax > min_parallax_deg))
        rows = [(disparity[temporal[j].queryIdx], 1 / points[j, 2]) for j in np.nonzero(valid)[0]
                if temporal[j].queryIdx in disparity]
        if len(rows) >= 12 and (best is None or len(rows) > len(best[0])):
            best = (np.array(rows), k)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--confirm-camera-setup', action='store_true')
    parser.add_argument('--step', type=int, default=10)
    parser.add_argument('--horizons', default='4,8,12', help='frame gaps tried for monocular depth')
    parser.add_argument('--segments', type=int, default=5)
    parser.add_argument('--bootstrap', type=int, default=200)
    parser.add_argument('--output')
    args = parser.parse_args()
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    confirm_camera_setup=args.confirm_camera_setup)
    horizons = [int(value) for value in args.horizons.split(',')]
    matcher, groups, frames = Matcher(), [], []
    for index in range(session.start, session.end, args.step):
        found = group_for(session, matcher, index, horizons)
        if found is not None:
            groups.append(found[0])
            frames.append(int(session.pairs[index][1].stem))
        if (index - session.start) % (20 * args.step) == 0:
            print(f'Frame {index + 1}/{session.end + 1}: {len(groups)} groups', flush=True)
    if len(groups) < 10:
        raise RuntimeError(f'Only {len(groups)} usable frame groups; need 10')
    offset, slopes, scale = fit_shared_offset(groups)
    expected_sign = -np.sign(session.pr[0, 3])  # d = -f*Tx / Z for this projection
    edges = np.linspace(min(frames), max(frames) + 1, args.segments + 1)
    segments = []
    for low, high in zip(edges, edges[1:]):
        chosen = [g for g, f in zip(groups, frames) if low <= f < high]
        if len(chosen) >= 6:
            segments.append(dict(first_frame=int(low), last_frame=int(high) - 1, groups=len(chosen),
                                 offset_px=fit_shared_offset(chosen)[0],
                                 ci95_px=bootstrap(chosen, max(50, args.bootstrap // 2))))
    ci = bootstrap(groups, args.bootstrap)
    focal_baseline = abs(session.pr[0, 3])
    observed_magnitude = focal_baseline / 5.0 + expected_sign * offset  # what the model triangulates
    reported_5m = float(focal_baseline / observed_magnitude) if observed_magnitude > 0 else None
    report = dict(recording=str(session.root), calibration=str(Path(args.calibration_dir).resolve()),
                  groups=len(groups), points=int(sum(len(g) for g in groups)),
                  offset_px=offset, ci95_px=ci, robust_residual_scale_px=scale,
                  slope_sign_matches_calibration=int(np.sum(np.sign(slopes) == expected_sign)),
                  slope_sign_opposite=int(np.sum(np.sign(slopes) == -expected_sign)),
                  depth_error_example=dict(
                      note='depth this calibration gives a point truly at 5 m if the offset is real; '
                           'None means wrong-sign disparity (rejected as behind the camera)',
                      true_m=5.0, reported_m=reported_5m),
                  segments=segments,
                  passed=bool(ci[0] <= 0 <= ci[1] and ci[1] - ci[0] < 4),
                  pass_rule='95% CI contains 0 and is narrower than +/-2 px',
                  frame_ids=frames)
    print(json.dumps({k: v for k, v in report.items() if k != 'frame_ids'}, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
