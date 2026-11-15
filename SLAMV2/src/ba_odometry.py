"""Stereo visual odometry with a local map and windowed bundle adjustment (this project's code).

Per frame:
1. ORB on the left and right images, spread over a 4x8 grid (features.detect_orb_bucketed);
   left-right matches on the same row give depth (depth_range) and the right-image column
   of each matched left keypoint (optionally refined to sub-pixel, refine_right_columns).
2. Prediction: frame-to-frame stereo PnP against the previous frame (odometry.estimate_motion),
   or constant velocity if that fails.
3. Local-map tracking: map points are projected with the prediction and matched within
   20 px (local_map.LocalMap.match); PnP RANSAC on those 3D-2D matches gives the pose. If it
   fails, the frame-to-frame pose is used; if both fail, tracking stops (no pose is invented).
4. Matched points get an observation (u, v, u_right when the keypoint has a stereo match,
   and sigma = 1.2^octave, ORB-SLAM's per-level pixel uncertainty). Stereo keypoints that
   matched nothing become new map points (strongest first).
5. Bundle adjustment (bundle_adjustment.py) over the last `window` frames: their poses (the
   oldest held fixed) and every point seen at least twice in the window. Observations whose
   error stays above `outlier_px` are dropped.
The idea follows ORB-SLAM's tracking + local mapping (Mur-Artal et al.), written here from
scratch on NumPy/OpenCV.

Any rectified pair works: focal_baseline is signed, -P_right[0,3], so u_right = u - fb / z.
KITTI has fb > 0 (positive disparity); the OV9281 rig has P_right[0,3] > 0, so fb < 0 and
u_left - u_right is negative. Left-right matches must have the sign of fb (no abs()).
"""

import numpy as np

from bundle_adjustment import bundle_adjust
from features import detect_orb, detect_orb_bucketed, match_orb
from local_map import LocalMap
from odometry import estimate_motion
import cv2


SCALE = 1.2  # cv2.ORB_create's default pyramid scale factor


class TrackingLost(RuntimeError):
    pass


def refine_right_columns(left, right, left_u, rows, right_u, half=3, search=3):
    """Sub-pixel right-image columns by SAD block matching on the full-resolution rows.

    ORB keypoints found on coarse pyramid levels have coarse positions, so their stereo
    disparity is coarse too (ORB-SLAM refines it the same way). For each match, a
    (2*half+1)^2 patch around the rounded left pixel is compared with right patches at
    integer shifts within +/-search of the matched column; a parabola through the best SAD
    and its two neighbours gives the sub-pixel shift. Returns (refined columns, refined mask);
    matches near the border or with the minimum at the search edge keep their column.
    """
    left_u, rows, right_u = (np.asarray(a, float) for a in (left_u, rows, right_u))
    refined, ok = right_u.copy(), np.zeros(len(right_u), bool)
    height, width = left.shape
    x_left, y = np.round(left_u).astype(int), np.round(rows).astype(int)
    x_right = np.round(right_u).astype(int)
    margin = half + search + 1
    inside = ((y >= half) & (y < height - half) & (x_left >= half) & (x_left < width - half) &
              (x_right >= margin) & (x_right < width - margin))
    if not inside.any():
        return refined, ok
    index = np.flatnonzero(inside)
    offsets = np.arange(-half, half + 1)
    patch_rows = y[index, None, None] + offsets[None, :, None]
    left_patch = left[patch_rows, x_left[index, None, None] + offsets[None, None, :]].astype(np.int32)
    shifts = np.arange(-search, search + 1)
    columns = x_right[index, None, None, None] + shifts[None, :, None, None] + offsets[None, None, None, :]
    right_patch = right[patch_rows[:, None], columns].astype(np.int32)
    sad = np.abs(right_patch - left_patch[:, None]).sum(axis=(2, 3)).astype(float)
    best = np.argmin(sad, axis=1)
    interior = (best > 0) & (best < len(shifts) - 1)
    rows_ok = np.flatnonzero(interior)
    a, b, c = (sad[rows_ok, best[rows_ok] + k] for k in (-1, 0, 1))
    curvature = a - 2 * b + c
    good = curvature > 0
    delta = np.where(good, (a - c) / (2 * np.where(good, curvature, 1)), 0)
    keep = rows_ok[good & (np.abs(delta) < 1)]
    target = index[keep]
    disparity = x_left[target] - (x_right[target] + shifts[best[keep]] + delta[good & (np.abs(delta) < 1)])
    refined[target] = left_u[target] - disparity
    ok[target] = True
    return refined, ok


def stereo_matches(features, right_features, focal_baseline, depth_range, max_rows_px=2.0,
                   disparity_px=(1.0, 256.0), matches=None):
    """{left keypoint index: (depth, right column)} for row-aligned matches of the right sign.

    Same row and disparity limits as stereo.estimate_sparse_stereo_depth, but the disparity
    u_left - u_right must have the sign of focal_baseline (= -P_right[0,3]).
    """
    if matches is None:
        matches = match_orb(features[1], right_features[1], len(features[0]) or 1)
    low, high = depth_range
    sign = np.sign(focal_baseline)
    result = {}
    for m in matches:
        (u, v), (u_right, v_right) = features[0][m.queryIdx].pt, right_features[0][m.trainIdx].pt
        disparity = sign * (u - u_right)
        if abs(v - v_right) > max_rows_px or not disparity_px[0] <= disparity <= disparity_px[1]:
            continue
        depth = abs(focal_baseline) / disparity
        if low <= depth <= high:
            result[m.queryIdx] = (depth, u_right)
    return result


class TrackedMap(LocalMap):
    """LocalMap whose points keep stable ids and their observations (frame, u, v, u_right, sigma)."""

    def clear(self):
        super().clear()
        self.ids = np.empty(0, int)
        self.observations = {}
        self.next_id = 0

    def add(self, *args, **kwargs):
        raise NotImplementedError('TrackedMap needs observations: use add_tracked')

    def add_tracked(self, points_world, descriptors, frame_index, observations):
        points_world = np.asarray(points_world, float).reshape(-1, 3)
        descriptors = np.asarray(descriptors, np.uint8).reshape(-1, 32)
        if not len(points_world) == len(descriptors) == len(observations):
            raise ValueError('One descriptor and one observation per point required')
        ids = np.arange(self.next_id, self.next_id + len(points_world))
        self.next_id += len(points_world)
        for point_id, observation in zip(ids, observations):
            self.observations[int(point_id)] = [tuple(observation)]
        self.points = np.vstack([self.points, points_world])
        self.descriptors = np.vstack([self.descriptors, descriptors])
        self.last_seen = np.r_[self.last_seen, np.full(len(points_world), frame_index)]
        self.ids = np.r_[self.ids, ids]
        if len(self.points) > self.max_points:  # keep the most recently seen
            keep = np.zeros(len(self.points), bool)
            keep[np.argsort(-self.last_seen, kind='stable')[:self.max_points]] = True
            self._keep(keep)

    def cull(self, frame_index):
        self._keep(self.last_seen >= frame_index - self.window_frames)

    def _keep(self, keep):
        for point_id in self.ids[~keep]:
            self.observations.pop(int(point_id), None)
        self.points, self.descriptors = self.points[keep], self.descriptors[keep]
        self.last_seen, self.ids = self.last_seen[keep], self.ids[keep]


class StereoBAOdometry:
    def __init__(self, intrinsic, focal_baseline, image_size, window=10, features=3000, new_points=600,
                 depth_range=(2.0, 80.0), outlier_px=4.0, max_map_points=20000, ba_iterations=6,
                 refine_stereo=False, bucketing=True, clahe=False, fast_threshold=20, min_init_points=40):
        """focal_baseline: signed f*b in px*m, -P_right[0,3] of the rectified pair."""
        self.intrinsic, self.inverse = np.asarray(intrinsic, float), np.linalg.inv(intrinsic)
        self.size = tuple(image_size)
        self.focal_baseline = float(focal_baseline)
        self.clahe = cv2.createCLAHE(2.0, (8, 8)) if clahe else None
        self.min_init_points = min_init_points
        self.window, self.features, self.new_points = window, features, new_points
        self.depth_range, self.outlier_px, self.ba_iterations = depth_range, outlier_px, ba_iterations
        self.map = TrackedMap(window_frames=window, max_points=max_map_points)
        self.poses, self.frames, self.previous = {}, [], None
        self.refine_stereo = refine_stereo
        self.detect = ((lambda image: detect_orb_bucketed(image, features, fast_threshold=fast_threshold))
                       if bucketing else (lambda image: detect_orb(image, features, fast_threshold)))

    def stereo(self, left, right):
        if self.clahe is not None:  # dark recordings: same equalisation as the low-light ORB
            left, right = self.clahe.apply(left), self.clahe.apply(right)
        features, right_features = self.detect(left), self.detect(right)
        stereo = stereo_matches(features, right_features, self.focal_baseline, self.depth_range,
                                matches=match_orb(features[1], right_features[1], self.features))
        if self.refine_stereo and stereo:
            keys = list(stereo)
            refined, ok = refine_right_columns(left, right, [features[0][k].pt[0] for k in keys],
                                               [features[0][k].pt[1] for k in keys], [stereo[k][1] for k in keys])
            for k, u_right, good in zip(keys, refined, ok):
                disparity = np.sign(self.focal_baseline) * (features[0][k].pt[0] - u_right)
                if good and disparity > 0:
                    stereo[k] = (abs(self.focal_baseline) / disparity, float(u_right))
        return features, stereo

    def camera_point(self, keypoint, depth):
        return depth * self.inverse @ [keypoint.pt[0], keypoint.pt[1], 1.0]

    def predict(self, features):
        """(pose T_wc, source): frame-to-frame PnP, else constant velocity."""
        previous_features, previous_stereo = self.previous
        last = self.poses[self.frames[-1]]
        paired = [m for m in match_orb(previous_features[1], features[1], self.features)
                  if m.queryIdx in previous_stereo]
        if len(paired) >= 30:
            points = [self.camera_point(previous_features[0][m.queryIdx], previous_stereo[m.queryIdx][0])
                      for m in paired]
            pixels = [features[0][m.trainIdx].pt for m in paired]
            try:
                transform, mask, _ = estimate_motion(points, pixels, self.intrinsic)
                if mask.sum() >= 30 and mask.mean() >= .3:
                    return last @ np.linalg.inv(transform), 'frame-to-frame'
            except (RuntimeError, ValueError):
                pass
        if len(self.frames) >= 2:
            before = self.poses[self.frames[-2]]
            return last @ np.linalg.inv(before) @ last, 'constant velocity'
        return None, 'none'

    def process(self, frame, left, right):
        """Pose T_world_camera of this frame and a dict of statistics."""
        features, stereo = self.stereo(left, right)
        keypoints = features[0]
        info = dict(frame=frame, stereo_points=len(stereo))
        matched = {}
        if not self.frames and len(stereo) < self.min_init_points:
            raise TrackingLost(f'frame {frame}: {len(stereo)} stereo points, need {self.min_init_points} to start')
        if not self.frames:
            pose, info['pose_source'] = np.eye(4), 'origin'
        else:
            prediction, source = self.predict(features)
            if prediction is None:
                raise TrackingLost(f'frame {frame}: no prediction')
            pose = None
            points, pixels, indices, keypoint_ids = self.map.match(features, prediction, self.intrinsic, self.size,
                                                                   return_keypoints=True)
            info['map_matches'] = len(indices)
            if len(indices) >= 30:
                try:
                    transform, mask, _ = estimate_motion(points, pixels, self.intrinsic)
                    if mask.sum() >= 30 and mask.mean() >= .3:
                        pose, source = np.linalg.inv(transform), 'local map'
                        matched = {int(k): int(i) for k, i, ok in zip(keypoint_ids, indices, mask) if ok}
                except (RuntimeError, ValueError):
                    pass
            if pose is None:
                if source != 'frame-to-frame':
                    raise TrackingLost(f'frame {frame}: local map and frame-to-frame tracking both failed')
                pose = prediction
            info['pose_source'], info['map_inliers'] = source, len(matched)
        for keypoint, index in matched.items():
            u, v = keypoints[keypoint].pt
            right = stereo[keypoint][1] if keypoint in stereo else np.nan
            self.map.observations[int(self.map.ids[index])].append((frame, u, v, right,
                                                                    SCALE ** keypoints[keypoint].octave))
        self.map.mark_seen(list(matched.values()), frame)
        fresh = sorted((k for k in stereo if k not in matched), key=lambda k: -keypoints[k].response)
        fresh = fresh[:self.new_points]
        if fresh:
            local = np.array([self.camera_point(keypoints[k], stereo[k][0]) for k in fresh])
            self.map.add_tracked(local @ pose[:3, :3].T + pose[:3, 3], features[1][fresh], frame,
                                 [(frame, *keypoints[k].pt, stereo[k][1], SCALE ** keypoints[k].octave)
                                  for k in fresh])
        info['new_points'] = len(fresh)
        self.poses[frame] = pose
        self.frames.append(frame)
        self.previous = (features, stereo)
        info.update(self.adjust())
        self.map.cull(frame)
        info['map_points'] = len(self.map)
        return self.poses[frame], info

    def adjust(self):
        window = self.frames[-self.window:]
        if len(window) < 2:
            return {}
        position = {f: n for n, f in enumerate(window)}
        cameras, points, observations, slots, used = [], [], [], [], []
        for row, point_id in enumerate(self.map.ids):
            history = [o for o in self.map.observations[int(point_id)] if o[0] >= window[0]]
            self.map.observations[int(point_id)] = history  # older frames are final now
            if len(history) < 2:
                continue
            for slot, observation in enumerate(history):
                cameras.append(position[observation[0]])
                points.append(len(used))
                observations.append(observation[1:])
                slots.append((int(point_id), slot))
            used.append(row)
        if not used:
            return dict(ba_observations=0)
        poses_cw = np.array([np.linalg.inv(self.poses[f]) for f in window])
        fixed = np.zeros(len(window), bool)
        fixed[0] = True
        adjusted, moved, errors, history = bundle_adjust(
            poses_cw, self.map.points[used], cameras, points, observations, self.intrinsic,
            self.focal_baseline, fixed, iterations=self.ba_iterations)
        for f, pose_cw in zip(window[1:], adjusted[1:]):
            self.poses[f] = np.linalg.inv(pose_cw)
        self.map.points[used] = moved
        drop = {}
        for (point_id, slot), error in zip(slots, errors):
            if error > self.outlier_px:
                drop.setdefault(point_id, []).append(slot)
        for point_id, bad in drop.items():
            for slot in sorted(bad, reverse=True):
                del self.map.observations[point_id][slot]
        return dict(ba_observations=len(observations), ba_points=len(used), ba_outliers=sum(map(len, drop.values())),
                    ba_cost_before=history[0], ba_cost_after=history[-1])
