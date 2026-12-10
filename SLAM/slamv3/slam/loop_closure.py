"""Loop closure: find places seen twice, verify them geometrically, and correct the odometry with a pose graph.

1. Keyframes: every `keyframe_step`-th posed frame of each odometry segment. Each gets ORB features (CLAHE + FAST 10),
   stereo points from left-right ORB matches, and a 32x20 contrast-normalised thumbnail for place recognition.
2. Candidates: keyframes at least `min_separation_s` apart, ranked by thumbnail cosine similarity.
3. Verification: stereo points of A -> ORB matches in B -> PnP, and the reverse; both directions must agree within
   10 cm / 3 deg (rejects most look-alike places).
4. Relocalisation (optional): frames odometry left unposed are linked to keyframes close in time (one-way PnP) or found
   by place recognition (two-way PnP). Links into one map piece must imply the same pose.
5. Pose graph: odometry edges between consecutive keyframes, plus loop and relocalisation edges; loop-joined segments
   are first brought into one frame, then optimised. Non-keyframes follow their keyframe's correction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from ..config import LoopParams
from .geometry import TrackingFailure, estimate_motion, pose_difference, relative
from .pose_graph import PoseGraph

_ORB = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
_CLAHE = cv2.createCLAHE(2.0, (8, 8))
_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def orb_features(image: np.ndarray):
    keypoints, descriptors = _ORB.detectAndCompute(_CLAHE.apply(image), None)
    return keypoints, descriptors if descriptors is not None else np.empty((0, 32), np.uint8)


def match(da: np.ndarray, db: np.ndarray, max_distance: int = 50) -> list:
    if not len(da) or not len(db):
        return []
    return [m for m in _MATCHER.match(da, db) if m.distance <= max_distance]


def thumbnail(image: np.ndarray) -> np.ndarray:
    small = cv2.resize(_CLAHE.apply(image), (32, 20), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small = (small - small.mean()) / (small.std() + 1e-6)
    return small / np.linalg.norm(small)


def stereo_points(kl, dl, kr, dr, P_left, P_right, max_depth: float = 10.0) -> dict[int, np.ndarray]:
    """3D points (left camera) of left keypoints matched in the right image of a rectified pair (signed geometry)."""
    matched = [m for m in match(dl, dr) if abs(kl[m.queryIdx].pt[1] - kr[m.trainIdx].pt[1]) <= 1.5]
    if not matched:
        return {}
    a = np.array([kl[m.queryIdx].pt for m in matched], float)
    b = np.array([kr[m.trainIdx].pt for m in matched], float)
    h = cv2.triangulatePoints(P_left, P_right, a.T, b.T).T
    out = {}
    for m, xa, xb, hh in zip(matched, a, b, h):
        if abs(hh[3]) < 1e-9:
            continue
        X = hh[:3] / hh[3]
        pa, pb = P_left @ np.r_[X, 1], P_right @ np.r_[X, 1]
        if not np.isfinite(X).all() or not .15 <= X[2] <= max_depth or pa[2] <= 0 or pb[2] <= 0:
            continue
        if max(np.linalg.norm(pa[:2] / pa[2] - xa), np.linalg.norm(pb[:2] / pb[2] - xb)) > 1.5:
            continue
        out[m.queryIdx] = X
    return out


@dataclass
class Keyframe:
    frame: int
    time_s: float
    keypoints: list = field(repr=False)
    descriptors: np.ndarray = field(repr=False)
    points: dict = field(repr=False)
    thumb: np.ndarray = field(repr=False)


def make_keyframe(frame: int, time_s: float, left: np.ndarray, right: np.ndarray, P_left, P_right) -> Keyframe:
    kl, dl = orb_features(left)
    kr, dr = orb_features(right)
    return Keyframe(frame, time_s, kl, dl, stereo_points(kl, dl, kr, dr, P_left, P_right), thumbnail(left))


def pnp_between(source: Keyframe, target: Keyframe, K, min_inliers: int) -> tuple[np.ndarray | None, int]:
    """T_target_source from source's stereo points and target's keypoints, or None."""
    paired = [m for m in match(source.descriptors, target.descriptors) if m.queryIdx in source.points]
    if len(paired) < min_inliers:
        return None, len(paired)
    try:
        T, mask, _ = estimate_motion([source.points[m.queryIdx] for m in paired], [target.keypoints[m.trainIdx].pt for m in paired], K)
    except TrackingFailure:
        return None, 0
    if mask.sum() < min_inliers or mask.mean() < .4:
        return None, int(mask.sum())
    return T, int(mask.sum())


def verify_loop(a: Keyframe, b: Keyframe, K, min_inliers: int = 30, max_trans_m: float = .10, max_rot_deg: float = 3.0):
    """Two-way PnP check. Returns (Z_ab = camera b in camera a, info) or (None, info)."""
    forward, n_ab = pnp_between(a, b, K, min_inliers)      # T_b_a
    if forward is None:
        return None, dict(inliers_ab=n_ab, reason='forward PnP rejected')
    backward, n_ba = pnp_between(b, a, K, min_inliers)     # T_a_b
    if backward is None:
        return None, dict(inliers_ab=n_ab, inliers_ba=n_ba, reason='reverse PnP rejected')
    t, r = pose_difference(np.eye(4), forward @ backward)
    info = dict(inliers_ab=n_ab, inliers_ba=n_ba, cycle_rotation_deg=r, cycle_translation_m=t)
    if r > max_rot_deg or t > max_trans_m:
        return None, dict(info, reason='forward and reverse disagree')
    z = np.linalg.inv(forward)
    z[:3, 3] = (z[:3, 3] + backward[:3, 3]) / 2
    return z, info


@dataclass
class LoopResult:
    poses: dict[int, np.ndarray]           # frame -> corrected T_world_camera
    component: dict[int, int]              # frame -> map piece (0 = largest)
    loops: list[dict]
    relocalized: list[int]
    stats: dict
    keyframe_positions_before: dict[int, np.ndarray] = field(default_factory=dict)


Event = Callable[[str, dict], None]


def close_loops(segments: dict[int, list[tuple[int, np.ndarray]]], unposed: list[int], recording, rectifier, params: LoopParams,
                progress: Callable[[float, str], None], cancel: Callable[[], bool], event: Event | None = None) -> LoopResult:
    """segments: odometry segment -> [(frame, T_world_camera in that segment's frame)]."""
    from ..data import Cancelled
    event = event or (lambda kind, data: None)
    times = recording.times_s()
    K = rectifier.K
    graph, frame_of, vo_pose, keyframes = PoseGraph(), {}, {}, []
    chosen_all = []
    for number, seg in segments.items():
        chosen = list(range(0, len(seg), params.keyframe_step))
        if chosen[-1] != len(seg) - 1:
            chosen.append(len(seg) - 1)
        chosen_all.append((number, seg, chosen))
    total = sum(len(c) for _, _, c in chosen_all)
    done = 0
    for number, seg, chosen in chosen_all:
        previous = None
        for position in chosen:
            if cancel():
                raise Cancelled()
            frame, pose = seg[position]
            graph.add_node(frame, pose)
            frame_of[frame], vo_pose[frame] = number, pose
            if previous is not None:
                gap = frame - previous
                graph.add_edge(previous, frame, relative(vo_pose[previous], pose),
                               params.odometry_sigma_rot_rad * np.sqrt(gap), params.odometry_sigma_trans_m * np.sqrt(gap))
            previous = frame
            kf = make_keyframe(frame, float(times[frame]), *rectifier.pair(*recording.pair(frame)), rectifier.P_left, rectifier.P_right)
            if len(kf.points) >= 20:
                keyframes.append(kf)
            done += 1
            if done % 20 == 0:
                progress(0.45 * done / total, f'keyframes {done}/{total}')
    before = {k: p[:3, 3].copy() for k, p in graph.poses.items()}

    # loops
    loops, tried = [], 0
    if keyframes:
        thumbs = np.array([k.thumb for k in keyframes])
        kt = np.array([k.time_s for k in keyframes])
        similarity = thumbs @ thumbs.T
        for b in range(len(keyframes)):
            if cancel():
                raise Cancelled()
            older = np.flatnonzero(kt <= kt[b] - params.min_separation_s)
            for a in older[np.argsort(-similarity[b, older])][:params.shortlist]:
                if similarity[b, a] < params.min_similarity:
                    break
                tried += 1
                z, info = verify_loop(keyframes[a], keyframes[b], K, params.min_inliers)
                if z is not None:
                    loop = dict(a=keyframes[a].frame, b=keyframes[b].frame, similarity=float(similarity[b, a]), **info)
                    loops.append(loop)
                    graph.add_edge(loop['a'], loop['b'], z, params.loop_sigma_rot_rad, params.loop_sigma_trans_m, 'loop')
                    event('loop', dict(a=loop['a'], b=loop['b']))
            if b % 20 == 0:
                progress(0.45 + 0.25 * b / len(keyframes), f'place recognition {b}/{len(keyframes)}: {len(loops)} loops')
    graph.chain_initialize(frame_of)

    # relocalisation of frames odometry could not pose
    relocalized = []
    if params.relocalize and keyframes and unposed:
        component_index = {k: n for n, members in enumerate(graph.components()) for k in members}
        kt = np.array([k.time_s for k in keyframes])
        thumbs = np.array([k.thumb for k in keyframes])
        for n, frame in enumerate(unposed):
            if cancel():
                raise Cancelled()
            q = make_keyframe(frame, float(times[frame]), *rectifier.pair(*recording.pair(frame)), rectifier.P_left, rectifier.P_right)
            links = []
            near = np.flatnonzero(np.abs(kt - q.time_s) <= 2.0)
            for k in near[np.argsort(np.abs(kt[near] - q.time_s))]:
                T, inl = pnp_between(keyframes[k], q, K, params.min_inliers)   # T_q_kf
                if T is not None:
                    links.append((k, np.linalg.inv(T), 'temporal'))
                if len(links) >= 4:
                    break
            if len(links) < 4 and len(q.points) >= 20:
                sim = thumbs @ q.thumb
                far = np.flatnonzero(np.abs(kt - q.time_s) > 2.0)
                for k in far[np.argsort(-sim[far])][:params.shortlist]:
                    if sim[k] < params.min_similarity or len(links) >= 4:
                        break
                    z, _ = verify_loop(keyframes[k], q, K, params.min_inliers)
                    if z is not None:
                        links.append((k, z, 'place'))
            implied = {}
            for k, z, _ in links:
                implied.setdefault(component_index[keyframes[k].frame], []).append(graph.poses[keyframes[k].frame] @ z)
            consistent = all(max(pose_difference(p[0], o)[0] for o in p[1:]) <= .10 and
                             max(pose_difference(p[0], o)[1] for o in p[1:]) <= 3.0 for p in implied.values() if len(p) > 1)
            if links and consistent:
                k0, z0, _ = links[0]
                graph.add_node(frame, graph.poses[keyframes[k0].frame] @ z0)
                frame_of[frame] = -frame - 1
                for k, z, mode in links:
                    graph.add_edge(keyframes[k].frame, frame, z, .01 if mode == 'temporal' else .02, .03 if mode == 'temporal' else .05,
                                   'reloc')
                relocalized.append(frame)
            if n % 25 == 0:
                progress(0.7 + 0.2 * n / len(unposed), f'relocalising {n}/{len(unposed)}: {len(relocalized)} placed')
        graph.chain_initialize(frame_of)

    progress(0.92, 'optimising the pose graph')
    loop_before = graph.edge_errors('loop')
    opt = graph.optimize()
    loop_after = graph.edge_errors('loop')

    # carry keyframe corrections to every frame; components by size
    components = graph.components()
    comp_of_key = {k: n for n, members in enumerate(components) for k in members}
    poses, comp = {}, {}
    for number, seg in segments.items():
        anchor = None
        for frame, pose in seg:
            if frame in graph.poses:
                anchor = frame
            poses[frame] = graph.poses[anchor] @ relative(vo_pose[anchor], pose)
            comp[frame] = comp_of_key[anchor]
    for frame in relocalized:
        poses[frame], comp[frame] = graph.poses[frame], comp_of_key[frame]
    sizes = {}
    for c in comp.values():
        sizes[c] = sizes.get(c, 0) + 1
    order = {c: n for n, c in enumerate(sorted(sizes, key=lambda c: -sizes[c]))}
    comp = {f: order[c] for f, c in comp.items()}
    stats = dict(keyframes=len(graph.poses) - len(relocalized), place_keyframes=len(keyframes), loop_candidates=tried, loops=len(loops),
                 loops_kept=sum(1 for e in graph.edges if e['kind'] == 'loop'), relocalized=len(relocalized), unposed_tried=len(unposed),
                 map_pieces=sorted(sizes.values(), reverse=True)[:6], optimisation=opt,
                 loop_error_before=dict(rot_deg=float(np.median(loop_before[0])) if len(loop_before[0]) else None,
                                        trans_m=float(np.median(loop_before[1])) if len(loop_before[1]) else None),
                 loop_error_after=dict(rot_deg=float(np.median(loop_after[0])) if len(loop_after[0]) else None,
                                       trans_m=float(np.median(loop_after[1])) if len(loop_after[1]) else None))
    progress(1.0, f"{len(loops)} loops, {len(relocalized)} frames relocalised")
    return LoopResult(poses, comp, loops, relocalized, stats, before)
