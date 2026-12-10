"""Place recognition and geometric loop verification between stereo keyframes.

1. Shortlist: a 32x20 contrast-normalised thumbnail per keyframe, compared by cosine
   similarity (cheap and global; enough to rank candidates, never trusted alone).
2. Verification: stereo points of keyframe A -> ORB matches in keyframe B -> PnP RANSAC
   (same estimate_motion as VO). The reverse direction (B's points into A) must agree
   within translation and rotation tolerances, which rejects most false loops in
   repetitive corridors.

A verified loop yields Z_ab = inverse(T_a) @ T_b, the pose-graph edge measurement.
"""

import cv2
import numpy as np

from features import match_orb
from odometry import estimate_motion


def thumbnail_descriptor(image):
    small = cv2.resize(cv2.createCLAHE(2.0, (8, 8)).apply(image), (32, 20), interpolation=cv2.INTER_AREA)
    vector = small.astype(np.float32).ravel()
    vector = (vector - vector.mean()) / (vector.std() + 1e-6)
    return vector / np.linalg.norm(vector)


def pnp_between(source, target, intrinsic, min_inliers):
    """T_target_source from source's stereo points and target's keypoints, or None."""
    paired = [m for m in match_orb(source['features'][1], target['features'][1], 3000)
              if m.distance <= 50 and m.queryIdx in source['points']]
    if len(paired) < min_inliers:
        return None, len(paired)
    try:
        transform, mask, _ = estimate_motion([source['points'][m.queryIdx] for m in paired],
                                             [target['features'][0][m.trainIdx].pt for m in paired], intrinsic)
    except (RuntimeError, ValueError):
        return None, 0
    if mask.sum() < min_inliers or mask.mean() < .4:
        return None, int(mask.sum())
    return transform, int(mask.sum())


def verify_loop(a, b, intrinsic, min_inliers=30, max_translation_m=.10, max_rotation_deg=3.0):
    """Two-way stereo PnP check. Returns (Z_ab, info) or (None, info)."""
    forward, inliers_ab = pnp_between(a, b, intrinsic, min_inliers)   # T_b_a
    if forward is None:
        return None, dict(inliers_ab=inliers_ab, reason='forward PnP rejected')
    backward, inliers_ba = pnp_between(b, a, intrinsic, min_inliers)  # T_a_b
    if backward is None:
        return None, dict(inliers_ab=inliers_ab, inliers_ba=inliers_ba, reason='reverse PnP rejected')
    cycle = forward @ backward
    rotation_deg = float(np.degrees(np.linalg.norm(cv2.Rodrigues(cycle[:3, :3])[0])))
    translation_m = float(np.linalg.norm(cycle[:3, 3]))
    info = dict(inliers_ab=inliers_ab, inliers_ba=inliers_ba, cycle_rotation_deg=rotation_deg,
                cycle_translation_m=translation_m)
    if rotation_deg > max_rotation_deg or translation_m > max_translation_m:
        return None, dict(info, reason='forward/reverse PnP disagree')
    # Average the two estimates of camera b in camera a's frame.
    z_forward, z_backward = np.linalg.inv(forward), backward
    z = z_forward.copy()
    z[:3, 3] = (z_forward[:3, 3] + z_backward[:3, 3]) / 2
    return z, info


def detect_loops(keyframes, intrinsic, min_separation_s=20.0, shortlist=8, min_similarity=.5, **verify):
    """keyframes: list of dicts with time_s, descriptor, features, points. Returns verified loops."""
    if not keyframes:
        return [], 0
    descriptors = np.array([k['descriptor'] for k in keyframes])
    times = np.array([k['time_s'] for k in keyframes])
    similarity = descriptors @ descriptors.T
    loops, tried = [], 0
    for b in range(len(keyframes)):
        older = np.flatnonzero(times <= times[b] - min_separation_s)
        if not len(older):
            continue
        ranked = older[np.argsort(-similarity[b, older])][:shortlist]
        for a in ranked:
            if similarity[b, a] < min_similarity:
                break
            tried += 1
            z, info = verify_loop(keyframes[a], keyframes[b], intrinsic, **verify)
            if z is not None:
                loops.append(dict(a=int(a), b=int(b), z=z, similarity=float(similarity[b, a]), **info))
    return loops, tried
