"""Checkerboard stereo calibration. Object coordinates and translations are meters."""

import cv2
import numpy as np


def board_points(pattern, square_size_m):
    if min(pattern) < 3 or not np.isfinite(square_size_m) or square_size_m <= 0:
        raise ValueError('Need at least 3x3 inner corners and a positive square size')
    points = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    points[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    return points * square_size_m


def align_right_corners(left, right, pattern):
    """Resolve square-board detector rotations using the near-parallel rig assumption.

    This uses image geometry, not the measured baseline. Rectification validation
    must still reject a bad result. Not a general solution for arbitrary rigs.
    """
    grid = right.reshape(pattern[1], pattern[0], 2)
    candidates = [grid, grid[::-1], grid[:, ::-1], grid[::-1, ::-1]]
    if pattern[0] == pattern[1]:
        transpose = grid.transpose(1, 0, 2)
        candidates += [transpose, transpose[::-1], transpose[:, ::-1], transpose[::-1, ::-1]]
    centered_left = left.reshape(-1, 2) - left.reshape(-1, 2).mean(axis=0)
    costs = []
    for candidate in candidates:
        xy = candidate.reshape(-1, 2)
        costs.append(np.mean(np.sum((centered_left - (xy - xy.mean(axis=0))) ** 2, axis=1)))
    best = int(np.argmin(costs))
    return np.ascontiguousarray(candidates[best].reshape(-1, 1, 2)), best, float(np.sqrt(costs[best]))


def fit_stereo(left, right, pattern, square_size_m, image_size):
    if len(left) != len(right) or len(left) < 10:
        raise ValueError('Need at least 10 paired calibration views')
    objects = [board_points(pattern, square_size_m) for _ in left]
    flags = cv2.CALIB_FIX_K3
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-8)
    rl, kl, dl, rvl, tvl = cv2.calibrateCamera(objects, left, image_size, None, None,
                                             flags=flags, criteria=criteria)
    rr, kr, dr, rvr, tvr = cv2.calibrateCamera(objects, right, image_size, None, None,
                                             flags=flags, criteria=criteria)
    fixed_rms, _, _, _, _, _, fixed_translation, _, _ = cv2.stereoCalibrate(
        objects, left, right, kl, dl, kr, dr, image_size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=criteria)
    # Jointly refine both intrinsics/distortions and the rigid transform. The
    # measured baseline is deliberately absent from this optimization.
    rms, kl, dl, kr, dr, rotation, translation, essential, fundamental = cv2.stereoCalibrate(
        objects, left, right, kl, dl, kr, dr, image_size,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3, criteria=criteria)
    r1, r2, p1, p2, q, roi1, roi2 = cv2.stereoRectify(
        kl, dl, kr, dr, image_size, rotation, translation,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    return dict(K_left=kl, D_left=dl, K_right=kr, D_right=dr,
                R_right_from_left=rotation, T_right_from_left_m=translation,
                E=essential, F=fundamental, R_rect_left=r1, R_rect_right=r2,
                P_rect_left=p1, P_rect_right=p2, Q=q,
                roi_left=roi1, roi_right=roi2,
                left_initial_rms_px=float(rl), right_initial_rms_px=float(rr), stereo_rms_px=float(rms),
                fixed_intrinsics_stereo_rms_px=float(fixed_rms),
                fixed_intrinsics_baseline_m=float(np.linalg.norm(fixed_translation)))


def vertical_errors(left, right, calibration):
    c = calibration
    l = cv2.undistortPoints(left, c['K_left'], c['D_left'], R=c['R_rect_left'], P=c['P_rect_left'])
    r = cv2.undistortPoints(right, c['K_right'], c['D_right'], R=c['R_rect_right'], P=c['P_rect_right'])
    return np.abs(l[:, 0, 1] - r[:, 0, 1])


DISTORTION_MODELS = {
    'k1k2p1p2': cv2.CALIB_FIX_K3,
    'k1k2k3p1p2': 0,
    'rational': cv2.CALIB_RATIONAL_MODEL,
}
CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-10)


def calibrate_camera_robust(objects, pixels, image_size, flags, outlier_factor=3.0):
    """calibrateCamera, then drop views whose RMS exceeds outlier_factor x median and refit once.

    Returns rms, K, D, kept indices, rejected [(index, view_rms)].
    """
    objects = [np.asarray(o, np.float32).reshape(-1, 1, 3) for o in objects]
    pixels = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in pixels]
    if len(objects) < 10:
        raise ValueError('Need at least 10 views per camera')
    rms, k, d, _, _, _, _, per_view = cv2.calibrateCameraExtended(
        objects, pixels, image_size, None, None, flags=flags, criteria=CRITERIA)
    per_view = per_view.ravel()
    limit = outlier_factor * np.median(per_view)
    kept = [i for i, error in enumerate(per_view) if error <= limit]
    rejected = [(i, float(error)) for i, error in enumerate(per_view) if error > limit]
    if rejected and len(kept) >= 10:
        rms, k, d, _, _ = cv2.calibrateCamera([objects[i] for i in kept], [pixels[i] for i in kept],
                                              image_size, k, d, flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS,
                                              criteria=CRITERIA)
    else:
        kept, rejected = list(range(len(objects))), []
    return float(rms), k, d, kept, rejected


def fit_stereo_variant(left_mono, right_mono, stereo, image_size, model='k1k2p1p2', joint=True):
    """left_mono/right_mono: (objects, pixels) of single-camera views (may include views the
    other camera missed). stereo: (objects, left_pixels, right_pixels) with common corner IDs.

    joint=False keeps the single-camera intrinsics and fits only R, T. joint=True then
    refines intrinsics, distortion and R, T together on the stereo views.
    The measured baseline never enters either objective.
    """
    flags = DISTORTION_MODELS[model]
    rl, kl, dl, kept_l, rejected_l = calibrate_camera_robust(*left_mono, image_size, flags)
    rr, kr, dr, kept_r, rejected_r = calibrate_camera_robust(*right_mono, image_size, flags)
    objects = [np.asarray(o, np.float32).reshape(-1, 1, 3) for o in stereo[0]]
    left = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in stereo[1]]
    right = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in stereo[2]]
    rms, kl, dl, kr, dr, rotation, translation, _, _ = cv2.stereoCalibrate(
        objects, left, right, kl, dl, kr, dr, image_size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=CRITERIA)
    fixed_rms, fixed_baseline = float(rms), float(np.linalg.norm(translation))
    if joint:
        rms, kl, dl, kr, dr, rotation, translation, _, _ = cv2.stereoCalibrate(
            objects, left, right, kl, dl, kr, dr, image_size,
            flags=cv2.CALIB_USE_INTRINSIC_GUESS | flags, criteria=CRITERIA)
    r1, r2, p1, p2, q, roi1, roi2 = cv2.stereoRectify(
        kl, dl, kr, dr, image_size, rotation, translation, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    return dict(K_left=kl, D_left=dl, K_right=kr, D_right=dr,
                R_right_from_left=rotation, T_right_from_left_m=translation,
                R_rect_left=r1, R_rect_right=r2, P_rect_left=p1, P_rect_right=p2, Q=q,
                roi_left=roi1, roi_right=roi2,
                left_rms_px=rl, right_rms_px=rr, stereo_rms_px=float(rms),
                fixed_intrinsics_stereo_rms_px=fixed_rms, fixed_intrinsics_baseline_m=fixed_baseline,
                rejected_left_mono_views=rejected_l, rejected_right_mono_views=rejected_r,
                distortion_model=model, joint_stereo_refinement=joint)


def stereo_transfer_errors(calibration, objects, left, right):
    """Held-out check of intrinsics AND extrinsics together.

    The board pose is solved from one camera only, moved through R, T and projected
    into the other camera. A constant horizontal bias here is a disparity offset.
    Returns signed (dx, dy) residuals in pixels: (left->right, right->left). They are
    kept apart because a disparity offset has opposite signs in the two directions.
    """
    c = calibration
    rotation = np.asarray(c['R_right_from_left'], float)
    translation = np.asarray(c['T_right_from_left_m'], float).reshape(3, 1)
    to_right, to_left = [], []
    for obj, pl, pr in zip(objects, left, right):
        obj = np.asarray(obj, np.float64).reshape(-1, 3)
        pl = np.asarray(pl, np.float64).reshape(-1, 2)
        pr = np.asarray(pr, np.float64).reshape(-1, 2)
        ok, rv, tv = cv2.solvePnP(obj, pl, c['K_left'], c['D_left'])
        if ok:
            r = rotation @ cv2.Rodrigues(rv)[0]
            t = rotation @ tv + translation
            to_right.append(cv2.projectPoints(obj, cv2.Rodrigues(r)[0], t, c['K_right'], c['D_right'])[0]
                            .reshape(-1, 2) - pr)
        ok, rv, tv = cv2.solvePnP(obj, pr, c['K_right'], c['D_right'])
        if ok:
            r = rotation.T @ cv2.Rodrigues(rv)[0]
            t = rotation.T @ (tv - translation)
            to_left.append(cv2.projectPoints(obj, cv2.Rodrigues(r)[0], t, c['K_left'], c['D_left'])[0]
                           .reshape(-1, 2) - pl)
    stack = lambda values: np.vstack(values) if values else np.empty((0, 2))
    return stack(to_right), stack(to_left)


def transfer_summary(to_right, to_left):
    both = np.vstack([to_right, to_left])
    if not len(both):
        return None
    norm = np.linalg.norm(both, axis=1)
    return dict(points=int(len(both)), rms_px=float(np.sqrt(np.mean(norm ** 2))),
                median_px=float(np.median(norm)), p95_px=float(np.percentile(norm, 95)),
                horizontal_bias_px=float((np.mean(to_right[:, 0]) - np.mean(to_left[:, 0])) / 2)
                if len(to_right) and len(to_left) else None,
                vertical_bias_px=float((np.mean(to_right[:, 1]) - np.mean(to_left[:, 1])) / 2)
                if len(to_right) and len(to_left) else None)
