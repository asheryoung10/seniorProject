"""Calibration from user-selected checkerboard frames.

Two methods:

full        Lens models of both cameras (calibrateCamera, seeded with the base calibration if there is one) and their
            relative pose (stereoCalibrate) from the board alone. Needs varied views: the board at clearly different
            distances (farthest/nearest >= 1.4) and tilted >= 25 deg, spread over the image. The board's known square
            size fixes the scale, so no disparity offset is applied; the square-size check reports how well it holds.

keep_lens   Lens models (K, D) and camera spacing |T| from a base calibration. The rotation between the cameras and the
            direction of T are refined on natural-scene matches of the recording (robust Sampson error), then the
            disparity offset is chosen so the board squares measure their true size. This is what works when the board
            was only seen at one distance (the Dec 7 clip): it fixes rectification and scale, not the lenses.

`recommend()` picks full when the selected views are varied enough, else keep_lens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Sequence

import cv2
import numpy as np

from .checkerboard import BoardSpec, PairDetection, coverage
from .model import StereoCalibration
from .quality import board_squares, mutual_sift_matches, row_check, solve_offset

Progress = Callable[[float, str], None]


@dataclass
class CalibrationResult:
    calibration: StereoCalibration
    method: str
    report: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def recommend(detections: Sequence[PairDetection], spec: BoardSpec, base: StereoCalibration | None) -> tuple[str, str]:
    """('full' | 'keep_lens', reason)."""
    if base is None:
        return 'full', 'no base calibration to keep the lenses from'
    cov = coverage(detections, spec, base)
    if cov['views'] >= 15 and cov['distance_ratio'] >= 1.4 and cov['max_tilt_deg'] >= 25:
        return 'full', f"{cov['views']} views, distances x{cov['distance_ratio']:.1f}, tilt up to {cov['max_tilt_deg']:.0f} deg"
    return 'keep_lens', (f"views not varied enough for lens calibration ({cov['views']} views, distances x{cov['distance_ratio']:.2f}, "
                         f"tilt <= {cov['max_tilt_deg']:.0f} deg; need >= 15, x1.4, 25 deg)")


# ------------------------------------------------------------------ full
def calibrate_full(detections: Sequence[PairDetection], spec: BoardSpec, image_size: tuple[int, int],
                   base: StereoCalibration | None = None, alpha: float = 0.4, progress: Progress | None = None) -> CalibrationResult:
    progress = progress or (lambda f, t: None)
    views = [d for d in detections if d.usable(spec)]
    if len(views) < 8:
        raise ValueError(f'{len(views)} usable stereo views selected; need at least 8')
    obj = spec.object_points()
    report, warnings, intr = {}, [], {}
    flags = cv2.CALIB_USE_INTRINSIC_GUESS if base is not None else 0
    for n, side in enumerate(('left', 'right')):
        progress(0.1 + 0.3 * n, f'lens model, {side} camera')
        singles = [getattr(d, side).corners for d in detections if getattr(d, side).clean(spec)]
        singles = singles[::max(1, len(singles) // 80)]
        K0 = base.K_left.copy() if base is not None and side == 'left' else base.K_right.copy() if base is not None else None
        D0 = (base.D_left if side == 'left' else base.D_right).copy().reshape(1, -1) if base is not None else None
        rms, K, D, *_ = cv2.calibrateCamera([obj] * len(singles), [c.astype(np.float32).reshape(-1, 1, 2) for c in singles],
                                            image_size, K0, D0, flags=flags)
        intr[side] = (K, D.ravel())
        report[f'{side}_rms_px'] = float(rms)
        report[f'{side}_views'] = len(singles)
        if rms > 0.6:
            warnings.append(f'{side} lens fit rms {rms:.2f} px is high (expect < 0.5)')
    progress(0.75, 'stereo pose')
    rms, *_, R, T, _, _ = cv2.stereoCalibrate([obj] * len(views), [v.left.corners.astype(np.float32).reshape(-1, 1, 2) for v in views],
                                              [v.right.corners.astype(np.float32).reshape(-1, 1, 2) for v in views],
                                              intr['left'][0], intr['left'][1], intr['right'][0], intr['right'][1], image_size,
                                              flags=cv2.CALIB_FIX_INTRINSIC)
    report['stereo_rms_px'] = float(rms)
    if rms > 1.0:
        warnings.append(f'stereo fit rms {rms:.2f} px is high')
    cal = StereoCalibration(image_size, intr['left'][0], intr['left'][1], intr['right'][0], intr['right'][1], R, T.ravel(), alpha=alpha)
    report['baseline_m'] = cal.baseline_m
    if not 0.05 < cal.baseline_m < 0.3:
        warnings.append(f'baseline {cal.baseline_m * 100:.1f} cm looks wrong for this rig')
    return _finish(cal, 'full', views, spec, report, warnings, progress)


# ------------------------------------------------------------------ keep lens
def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def _sampson_px(R, T, a, b, f):
    E = _skew(T) @ R
    a = np.c_[a, np.ones(len(a))]
    b = np.c_[b, np.ones(len(b))]
    ea, etb = a @ E.T, b @ E
    return f * np.sum(b * ea, 1) / np.sqrt(ea[:, 0] ** 2 + ea[:, 1] ** 2 + etb[:, 0] ** 2 + etb[:, 1] ** 2)


def _update(R, T, delta):
    """delta[:3] rotates R, delta[3:] tilts T on its sphere (|T| fixed)."""
    norm = np.linalg.norm(T)
    d = T / norm
    helper = np.array([0, 1.0, 0]) if abs(d[1]) < .9 else np.array([1.0, 0, 0])
    e1 = np.cross(d, helper); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    t = d + delta[3] * e1 + delta[4] * e2
    return cv2.Rodrigues(np.asarray(delta[:3], float))[0] @ R, norm * t / np.linalg.norm(t)


def refine_rotation(cal: StereoCalibration, recording, frames: Sequence[int], gate_px: float = 8.0, huber_px: float = 1.0,
                    iterations: int = 30) -> tuple[StereoCalibration, dict]:
    """Refine R and the direction of T on scene matches of raw frames (K, D, |T| fixed). Robust Gauss-Newton."""
    left_pts, right_pts = [], []
    for i in frames:
        a, b = mutual_sift_matches(*recording.pair(i))
        left_pts.append(a); right_pts.append(b)
    a = cv2.undistortPoints(np.vstack(left_pts).reshape(-1, 1, 2), cal.K_left, cal.D_left).reshape(-1, 2)
    b = cv2.undistortPoints(np.vstack(right_pts).reshape(-1, 1, 2), cal.K_right, cal.D_right).reshape(-1, 2)
    f = float(np.mean([cal.K_left[0, 0], cal.K_left[1, 1], cal.K_right[0, 0], cal.K_right[1, 1]]))
    R, T = cal.R.copy(), cal.T.copy()
    used = np.abs(_sampson_px(R, T, a, b, f)) <= gate_px
    if used.sum() < 50:
        raise ValueError(f'only {int(used.sum())} scene matches agree with the base calibration within {gate_px} px')
    a, b = a[used], b[used]
    for _ in range(iterations):
        r = _sampson_px(R, T, a, b, f)
        w = np.minimum(1, huber_px / np.maximum(np.abs(r), 1e-12))
        J = np.empty((len(r), 5))
        for k in range(5):
            step = np.zeros(5); step[k] = 1e-6
            J[:, k] = (_sampson_px(*_update(R, T, step), a, b, f) - r) / 1e-6
        delta = -np.linalg.solve((J * w[:, None]).T @ J + 1e-9 * np.eye(5), (J * w[:, None]).T @ r)
        R, T = _update(R, T, delta)
        if np.linalg.norm(delta) < 1e-10:
            break
    change = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R @ cal.R.T)[0])))
    new = cal.copy()
    new.R, new.T = R, T
    new.right_shift_px, new.row_fit = 0.0, None
    new.rectify()
    return new, dict(matches=int(used.sum()), rotation_change_deg=change,
                     sampson_median_px=float(np.median(np.abs(_sampson_px(R, T, a, b, f)))))


def calibrate_keep_lens(detections: Sequence[PairDetection], spec: BoardSpec, base: StereoCalibration, recording,
                        passes: int = 3, alpha: float = 0.4, progress: Progress | None = None) -> CalibrationResult:
    progress = progress or (lambda f, t: None)
    views = [d for d in detections if d.usable(spec)]
    if len(views) < 5:
        raise ValueError(f'{len(views)} usable stereo views selected; need at least 5')
    cal = base.copy()
    cal.alpha = alpha
    report, warnings = dict(base=base.name, passes=[]), []
    n = len(recording)
    frames = list(range(0, n, max(1, n // 25)))
    for p in range(passes):
        progress(0.1 + 0.6 * p / passes, f'rotation from the scene, pass {p + 1}/{passes}')
        cal, info = refine_rotation(cal, recording, frames)
        report['passes'].append(info)
    return _finish(cal, 'keep_lens', views, spec, report, warnings, progress, fit_offset=True)


# ------------------------------------------------------------------ shared
def _finish(cal: StereoCalibration, method: str, views: Sequence[PairDetection], spec: BoardSpec, report: dict,
            warnings: list[str], progress: Progress, fit_offset: bool = False) -> CalibrationResult:
    rows_cols = (spec.inner[1], spec.inner[0])
    pairs = [(v.left.corners, v.right.corners) for v in views]
    if fit_offset:
        progress(0.8, 'depth scale from the board squares')
        cal.right_shift_px = solve_offset(cal, pairs, rows_cols, spec.square_m)
        if abs(cal.right_shift_px) > 30:
            warnings.append(f'disparity offset {cal.right_shift_px:.1f} px is very large')
    sq = board_squares(cal, pairs, rows_cols)
    z = sq[:, 1]
    report.update(views=len(views), offset_px=float(cal.right_shift_px),
                  square_mm=dict(true=spec.square_m * 1000, median=float(1000 * np.median(sq[:, 0])),
                                 p10=float(1000 * np.percentile(sq[:, 0], 10)), p90=float(1000 * np.percentile(sq[:, 0], 90))),
                  board_distance_m=[float(np.nanmin(z)), float(np.nanmedian(z)), float(np.nanmax(z))])
    err = abs(report['square_mm']['median'] / report['square_mm']['true'] - 1)
    if err > 0.03:
        warnings.append(f"board squares measure {report['square_mm']['median']:.0f} mm in 3D (true {spec.square_m * 1000:.0f} mm)")
    if method == 'keep_lens' and np.nanmax(z) / np.nanmin(z) < 1.5:
        warnings.append('board seen at one distance only: offset and camera spacing cannot be told apart, |T| is taken from the base')
    cal.metadata = dict(status=f'checkerboard_{method}', calibrated_at=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                        board=dict(squares=[spec.squares_x, spec.squares_y], square_m=spec.square_m, top_left=spec.top_left),
                        frames_used=[v.index for v in views], report=report)
    progress(1.0, 'done')
    return CalibrationResult(cal, method, report, warnings)


def validate(result: CalibrationResult, recording) -> dict:
    """Rectified row check on the recording (adds to the result's report)."""
    rows = row_check(result.calibration, recording)
    result.report['row_check'] = rows
    result.calibration.metadata.setdefault('report', {})['row_check'] = rows
    if not rows['ok']:
        result.warnings.append(f"rectified rows are off by {rows['median_abs_dv_px']:.2f} px (median); expect <= 1.2")
    return rows
