"""Relocalize frames that VO left without a pose, against posed keyframes.

Rules (no gate is loosened relative to VO or loop closure):
- Keyframes within `temporal_window_s` of the frame (before or after it): one-way PnP
  from the keyframe's stereo points into the frame, with the VO gates (>= min_inliers,
  >= 40% inliers). VO only looks backwards, so keyframes *after* a gap are new evidence.
- Other keyframes, shortlisted by thumbnail similarity: two-way PnP that must agree
  (loop_closure.verify_loop), because repetitive corridors produce look-alikes.
- Links into the same component must imply the same camera pose (within tolerance);
  otherwise the frame is ambiguous and gets no pose. Links into different components
  are kept: the frame then joins those components in the pose graph.
"""

import cv2
import numpy as np

from loop_closure import pnp_between, verify_loop


def pose_difference(a, b):
    delta = np.linalg.inv(a) @ b
    return float(np.linalg.norm(delta[:3, 3])), float(np.degrees(np.linalg.norm(cv2.Rodrigues(delta[:3, :3])[0])))


def find_links(frame, keyframes, intrinsic, temporal_window_s=2.0, shortlist=8, min_similarity=.5,
               min_inliers=30, max_links=4):
    """Candidate keyframe links for one unposed frame: list of (keyframe index, Z_kf_frame, info)."""
    times = np.array([k['time_s'] for k in keyframes])
    near = np.flatnonzero(np.abs(times - frame['time_s']) <= temporal_window_s)
    near = near[np.argsort(np.abs(times[near] - frame['time_s']))]
    links = []
    for index in near:
        transform, inliers = pnp_between(keyframes[index], frame, intrinsic, min_inliers)  # T_frame_kf
        if transform is not None:
            links.append((int(index), np.linalg.inv(transform), dict(mode='temporal', inliers=inliers)))
        if len(links) >= max_links:
            return links
    if len(frame['points']) >= 20:
        descriptors = np.array([k['descriptor'] for k in keyframes])
        similarity = descriptors @ frame['descriptor']
        far = np.flatnonzero(np.abs(times - frame['time_s']) > temporal_window_s)
        for index in far[np.argsort(-similarity[far])][:shortlist]:
            if similarity[index] < min_similarity or len(links) >= max_links:
                break
            z, info = verify_loop(keyframes[index], frame, intrinsic, min_inliers=min_inliers)
            if z is not None:
                links.append((int(index), z, dict(mode='place_recognition', **info)))
    return links


def consistent_links(links, keyframe_pose, component_of, max_translation_m=.10, max_rotation_deg=3.0):
    """Drop the frame (return []) if two links into one component imply different poses."""
    implied = {}
    for index, z, _ in links:
        implied.setdefault(component_of(index), []).append(keyframe_pose(index) @ z)
    for poses in implied.values():
        for other in poses[1:]:
            translation, rotation = pose_difference(poses[0], other)
            if translation > max_translation_m or rotation > max_rotation_deg:
                return []
    return links
