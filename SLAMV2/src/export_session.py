"""Recorded stereo_export input only. No benchmark poses or ground truth."""

from collections import deque
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from features import detect_orb, match_orb
from odometry import accumulate_camera_pose, estimate_motion
from calibration_validation import require_usable_calibration
from dense_depth import DenseStereo, depth_to_points, rectified_valid_mask
from klt_frontend import KltFrontEnd
from local_map import LocalMap, describe_corners
from sparse_map import inlier_observations, transform_points


def triangulate_matches(left_features, right_features, projection_left, projection_right):
    """Use signed projection geometry; never abs(disparity) to force positive depth."""
    kl, dl = left_features
    kr, dr = right_features
    matches = match_orb(dl, dr, 3000)
    matched = [m for m in matches if m.distance <= 50 and
               abs(kl[m.queryIdx].pt[1] - kr[m.trainIdx].pt[1]) <= 1.5]
    if not matched:
        return {}
    left = np.array([kl[m.queryIdx].pt for m in matched], np.float64)
    right = np.array([kr[m.trainIdx].pt for m in matched], np.float64)
    homogeneous = cv2.triangulatePoints(projection_left, projection_right, left.T, right.T)
    result = {}
    for match, xy_l, xy_r, h in zip(matched, left, right, homogeneous.T):
        if abs(h[3]) < 1e-9:
            continue
        point = h[:3] / h[3]
        projected_l = projection_left @ np.r_[point, 1]
        projected_r = projection_right @ np.r_[point, 1]
        if not np.isfinite(point).all() or not .15 <= point[2] <= 10:
            continue
        if projected_l[2] <= 0 or projected_r[2] <= 0:
            continue
        if max(np.linalg.norm(projected_l[:2] / projected_l[2] - xy_l),
               np.linalg.norm(projected_r[:2] / projected_r[2] - xy_r)) > 1.5:
            continue
        result[match.queryIdx] = point
    return result


class LowLightOrb:
    """CLAHE then ORB with FAST threshold 10, used identically on every image.

    Only detection/description sees the equalized image. Displayed images and
    map intensities stay the rectified originals. On stereo_export 2 this raised
    the median left keypoints per frame from 90 to about 1,450 (80 sampled pairs).
    """

    name = 'clahe2.0_8x8+orb_fast10'

    def __init__(self, nfeatures=3000):
        self.nfeatures = nfeatures
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __call__(self, image):
        return detect_orb(self.clahe.apply(image), self.nfeatures, fast_threshold=10)


class DefaultOrb:
    name = 'orb_fast20'

    def __call__(self, image):
        return detect_orb(image, 3000)


class ExportPlaybackSession:
    def __init__(self, root, calibration_dir, sequence='stereo_export', start=0, frames=None,
                 confirm_camera_setup=False, continue_preview=False, low_light_features=True,
                 dense_depth=False, dense_stride=4, recovery=False, max_gap=15, min_init_points=40,
                 reference_frames=3, front_end='orb', max_depth_m=10.0, local_map=False):
        self.continue_preview = continue_preview
        if front_end not in ('orb', 'klt'):
            raise ValueError("front_end must be 'orb' or 'klt'")
        if front_end == 'klt' and not recovery:
            raise ValueError('The KLT front end runs with recovery=True')
        self.front_end, self.max_depth_m = front_end, max_depth_m
        if local_map and not recovery:
            raise ValueError('The local map runs with recovery=True')
        # Fallback tracking against recent keyframes' points; cleared at every new segment.
        self.local_map = LocalMap() if local_map else None
        self.velocity = np.zeros(6)  # per-frame [rotation vector, translation] for prediction
        # Recovery: bridge failed frames from recent keyframes; after max_gap frames
        # without a pose, start a new, explicitly numbered segment (unconnected origin).
        self.recovery = recovery
        self.max_gap, self.min_init_points = max_gap, min_init_points
        self.references = deque(maxlen=reference_frames)
        self.segment, self.segment_active, self.last_posed_index = 0, False, None
        self.tracking_state = 'tracking'
        self.detect = LowLightOrb() if low_light_features else DefaultOrb()
        self.tracking_warning = None
        self.root = Path(root).expanduser().resolve()
        directory = Path(calibration_dir).expanduser().resolve()
        model = json.loads((directory / 'stereo_calibration.json').read_text())
        if model['units'] != 'meters':
            raise ValueError('Calibration translations must use meters')
        intended_root = Path(model.get('recording_root', model['source'])).expanduser().resolve()
        if intended_root != self.root and not confirm_camera_setup:
            raise ValueError('Different recording: verify unchanged cameras, stream order, lenses, '
                             'focus, mounting and resolution, then use --confirm-camera-setup')
        require_usable_calibration(model)
        self.size = tuple(model['image_size'])
        self.pl = np.array(model['P_rect_left'], np.float64)
        self.pr = np.array(model['P_rect_right'], np.float64)
        if not np.allclose(self.pl[:, 3], 0):
            raise ValueError('Expected zero reference-camera projection offset')
        self.intrinsic = self.pl[:, :3].copy()
        # ORB stays on in KLT mode: it feeds the overlay and keyframe descriptors.
        self.klt = KltFrontEnd(self.pl, self.pr, max_depth_m) if front_end == 'klt' else None
        # Recompute maps from the matrices so stale external map files cannot be used.
        self.maps = []
        for side in ['left', 'right']:
            self.maps.append(cv2.initUndistortRectifyMap(np.array(model[f'K_{side}']),
                np.array(model[f'D_{side}']), np.array(model[f'R_rect_{side}']),
                np.array(model[f'P_rect_{side}']), self.size, cv2.CV_32FC1))
        # Dense SGBM depth is optional: it costs far more time per frame than ORB.
        self.dense = (DenseStereo(self.pl, self.pr, rectified_valid_mask(*self.maps[0], self.size))
                      if dense_depth else None)
        self.dense_stride = dense_stride
        self.pairs, self.missing = [], 0
        seen = set()
        with (self.root / 'timestamps.csv').open(newline='') as stream:
            for row in csv.reader(stream):
                if len(row) != 3:
                    raise ValueError('Expected timestamp,left_path,right_path without header')
                lp, rp = self.root / row[1], self.root / row[2]
                if model.get('input_image_state') == 'raw':
                    if (lp.resolve().parent != self.root / 'left' or
                            rp.resolve().parent != self.root / 'right'):
                        raise ValueError('Automatic rectification requires raw left/ and right/ images; '
                                         'do not supply leftRectified/ or rightRectified/')
                if lp.stem != rp.stem or lp.stem in seen:
                    raise ValueError('Stereo filenames mismatch or duplicate frame IDs')
                seen.add(lp.stem)
                if lp.is_file() and rp.is_file():
                    self.pairs.append((int(row[0]), lp, rp))
                else:
                    self.missing += 1
        if not self.pairs or any(b[0] <= a[0] for a, b in zip(self.pairs, self.pairs[1:])):
            raise ValueError('No valid timestamp-ordered stereo pairs')
        count = len(self.pairs) - start if frames is None else frames
        if start < 0 or count < 2 or start + count > len(self.pairs):
            raise ValueError('Requested range must contain at least two available pairs')
        self.start, self.end, self.index = start, start + count - 1, start
        self.pose = np.eye(4)
        self.map_points = np.empty((0, 3))
        self.map_intensities = np.empty(0, np.uint8)
        self.dense_points = np.empty((0, 3))
        self.dense_intensities = np.empty(0, np.uint8)
        self.left, self.right = self.read_pair(start)
        self.features = self.detect(self.left)
        self.right_features = self.detect(self.right)
        self.depth = self.dense.depth(self.left, self.right) if self.dense else None
        if self.recovery:
            self.pose = None
            frame = self.klt.prepare(self.left, self.right) if self.klt else None
            points = frame['points'] if frame else self.stereo_points(start, self.features, self.right_features)
            self.accept_frame(start, self.features, self.left, self.depth, points, klt=frame)

    def read_pair(self, index):
        result = []
        for path, maps in zip(self.pairs[index][1:], self.maps):
            image = cv2.imread(str(path), 0)
            if image is None or image.shape[::-1] != self.size:
                raise RuntimeError(f'Cannot read image at calibrated resolution: {path}')
            result.append(cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR))
        return tuple(result)

    def packet(self, elapsed=0, count=0, inliers=0, reprojection=None):
        timestamp = (self.pairs[self.index][0] - self.pairs[self.start][0]) / 1e9
        interval = ((self.pairs[self.index][0] - self.pairs[self.index-1][0]) / 1e9
                    if self.index > self.start else (self.pairs[self.start+1][0] - self.pairs[self.start][0]) / 1e9)
        return dict(index=self.index, start=self.start, end=self.end,
                    source_frame_id=int(self.pairs[self.index][1].stem),
                    left=self.left, right=self.right, keypoints=self.features[0],
                    right_keypoints=self.right_features[0],
                    pose=self.pose.copy() if self.tracking_warning is None and self.pose is not None else None,
                    segment=self.segment if self.recovery else None, tracking_state=self.tracking_state,
                    tracking_warning=self.tracking_warning,
                    intrinsic=self.intrinsic.copy(),
                    map_points_world=self.map_points, map_intensities=self.map_intensities,
                    depth=self.depth, dense_points_world=self.dense_points,
                    dense_intensities=self.dense_intensities,
                    dense_valid_fraction=None if self.depth is None else float(np.isfinite(self.depth).mean()),
                    truth=None, timestamp=timestamp, interval=interval, compute_ms=1000 * elapsed,
                    inliers=inliers, correspondences=count, reprojection=reprojection,
                    finished=self.index == self.end, timing='Recording timestamps (ns assumed)',
                    feature_front_end=self.detect.name,
                    tracking_front_end=self.klt.name if self.klt else 'orb_descriptor_matching',
                    warning=f'No ground truth; preliminary calibration; {self.missing} missing CSV pairs excluded')

    def stereo_points(self, index, features, right_features):
        return triangulate_matches(features, right_features, self.pl, self.pr)

    def motion_between(self, reference, features, index):
        """PnP from a keyframe's stereo points to frame `index`; same gates as motion_to."""
        name = self.pairs[index][1].name
        paired = [m for m in match_orb(reference['features'][1], features[1], 3000)
                  if m.distance <= 50 and m.queryIdx in reference['points']]
        if len(paired) < 20:
            raise RuntimeError(f'{name}: {len(paired)} usable 3D-2D matches (need 20)')
        objects = [reference['points'][m.queryIdx] for m in paired]
        transform, mask, errors = estimate_motion(objects, [features[0][m.trainIdx].pt for m in paired],
                                                  self.intrinsic)
        if mask.sum() < 20 or mask.mean() < .4:
            raise RuntimeError(f'{name}: {int(mask.sum())}/{len(mask)} pose inliers; need 20 and 40%')
        return objects, paired, transform, mask, errors

    def track_from(self, reference, index, features, frame):
        """Pose of frame `index` from one keyframe: KLT tracks or ORB descriptor matches.

        Returns T_frame_reference, sparse world points and intensities (with the keyframe's
        pose), correspondence count, inlier count and median reprojection error.
        """
        if self.klt is None:
            objects, paired, transform, mask, errors = self.motion_between(reference, features, index)
            points, intensities = inlier_observations(objects, mask, reference['pose'],
                                                      reference['features'][0], paired, reference['image'])
            return transform, points, intensities, len(paired), mask, errors
        objects, _, used, transform, mask, errors = self.klt.motion(
            reference['klt'], frame, self.intrinsic, self.pairs[index][1].name)
        pixels = np.rint(reference['klt']['corners'][used[mask]]).astype(int)
        points = transform_points(np.asarray(objects)[mask], reference['pose'])
        return transform, points, reference['image'][pixels[:, 1], pixels[:, 0]].copy(), len(used), mask, errors

    def accept_frame(self, index, features, image, depth, points, pose=None, klt=None):
        """Give frame `index` a pose (tracked) or, if no segment is active, try to start one."""
        if pose is None and not self.segment_active:
            if len(points) < self.min_init_points:
                self.tracking_state = 'initializing'
                self.tracking_warning = (f'Waiting for a frame with >= {self.min_init_points} stereo points '
                                         f'({len(points)} here); no pose')
                return
            self.segment += 1
            self.segment_active, pose = True, np.eye(4)
            self.tracking_state = 'new_segment'
            self.velocity = np.zeros(6)
            if self.local_map is not None:
                self.local_map.clear()  # a new origin: old map points are in another frame
        if pose is None:
            return
        if self.tracking_state != 'new_segment' and self.last_posed_index is not None and self.pose is not None:
            step = np.linalg.inv(self.pose) @ pose
            gap = index - self.last_posed_index
            self.velocity = np.r_[cv2.Rodrigues(step[:3, :3])[0].ravel(), step[:3, 3]] / gap
        self.pose, self.tracking_warning, self.last_posed_index = pose, None, index
        if len(points) >= 20:
            self.references.append(dict(index=index, features=features, points=points, image=image, pose=pose,
                                        klt=klt))
            if self.local_map is not None:
                keys = np.array(sorted(points), int)
                if klt is not None:
                    keys, descriptors = describe_corners(klt['image'], klt['corners'], keys)
                else:
                    descriptors = features[1][keys]
                if len(keys):
                    self.local_map.add(transform_points([points[k] for k in keys], pose), descriptors, index)
        if self.local_map is not None:
            self.local_map.cull(index)
        if self.dense is not None:
            # This frame's own depth map with this frame's own pose.
            camera_points, self.dense_intensities = depth_to_points(depth, image, self.intrinsic, self.dense_stride)
            self.dense_points = transform_points(camera_points, pose)

    def predicted_pose(self, index):
        """Constant-velocity prediction from the last posed frame."""
        gap = index - self.last_posed_index
        motion = np.eye(4)
        motion[:3, :3] = cv2.Rodrigues(self.velocity[:3] * gap)[0]
        motion[:3, 3] = self.velocity[3:] * gap
        return self.pose @ motion, gap

    def track_local_map(self, index, features, left, frame=None):
        """PnP of guided map matches. Returns pose, world points, intensities, counts or raises.

        In KLT mode the map holds descriptors of Shi-Tomasi corners, so the query must be the
        current frame's corners described the same way; ORB-detector keypoints sit elsewhere.
        """
        if frame is not None:
            kept, descriptors = describe_corners(frame['image'], frame['corners'], np.arange(len(frame['corners'])))
            features = ([cv2.KeyPoint(*map(float, frame['corners'][i]), 31) for i in kept], descriptors)
        predicted, gap = self.predicted_pose(index)
        name = self.pairs[index][1].name
        # Constant velocity is off by ~26 px (median) on handheld 10 fps video, so search
        # narrow first, then wide (ratio test guards ambiguity), then re-match at 10 px
        # around the first PnP pose.
        growth = 1 + .5 * (gap - 1)
        for scale in [growth, 3 * growth]:
            objects, pixels, used = self.local_map.match(features, predicted, self.intrinsic, self.size,
                                                         radius_scale=scale)
            if len(objects) >= 20:
                break
        if len(objects) < 20:
            raise RuntimeError(f'{name}: {len(objects)} local-map matches (need 20)')
        transform, mask, errors = estimate_motion(objects, pixels, self.intrinsic)  # T_camera_world
        refined = self.local_map.match(features, np.linalg.inv(transform), self.intrinsic, self.size,
                                       radius_scale=.5)
        if len(refined[0]) >= 20:
            try:
                candidate = estimate_motion(refined[0], refined[1], self.intrinsic)
                if candidate[1].sum() >= mask.sum():
                    (objects, pixels, used), (transform, mask, errors) = refined, candidate
            except RuntimeError:
                pass
        if mask.sum() < 20 or mask.mean() < .4:
            raise RuntimeError(f'{name}: {int(mask.sum())}/{len(mask)} local-map inliers; need 20 and 40%')
        self.local_map.mark_seen(used[mask], index)
        px = np.rint(pixels[mask]).astype(int)
        return (np.linalg.inv(transform), objects[mask], left[px[:, 1], px[:, 0]].copy(),
                len(objects), mask, errors)

    def step_with_recovery(self):
        begin = perf_counter()
        index = self.index + 1
        left, right = self.read_pair(index)
        features, right_features = self.detect(left), self.detect(right)
        frame = self.klt.prepare(left, right) if self.klt else None
        points = frame['points'] if frame else self.stereo_points(index, features, right_features)
        depth = self.dense.depth(left, right) if self.dense else None
        self.map_points, self.map_intensities = np.empty((0, 3)), np.empty(0, np.uint8)
        self.dense_points, self.dense_intensities = np.empty((0, 3)), np.empty(0, np.uint8)
        count, inliers, reprojection, pose, reasons = 0, 0, None, None, []
        if self.segment_active:
            for reference in reversed(self.references):
                try:
                    # Sparse points belong to the keyframe: track_from uses its pose, not the new one.
                    transform, self.map_points, self.map_intensities, count, mask, errors = self.track_from(
                        reference, index, features, frame)
                except RuntimeError as error:
                    reasons.append(f'from {self.pairs[reference["index"]][1].name}: {error}')
                    continue
                pose = accumulate_camera_pose(reference['pose'], transform)
                inliers, reprojection = int(mask.sum()), float(np.median(errors[mask]))
                self.tracking_state = 'tracking' if reference['index'] == index - 1 else 'bridged'
                break
            if pose is None and self.local_map is not None and len(self.local_map):
                try:
                    pose, self.map_points, self.map_intensities, count, mask, errors = self.track_local_map(
                        index, features, left, frame)
                    inliers, reprojection = int(mask.sum()), float(np.median(errors[mask]))
                    self.tracking_state = 'local_map'
                except RuntimeError as error:
                    reasons.append(f'local map: {error}')
            if pose is None:
                gap = index - self.last_posed_index
                if gap > self.max_gap or not self.references:
                    self.segment_active = False
                    self.references.clear()
                    self.tracking_state = 'lost'
                    self.tracking_warning = (f'Segment {self.segment} ended: no pose for {gap} frames; '
                                             'a new segment has an unconnected origin')
                else:
                    self.tracking_state = 'bridging'
                    self.tracking_warning = (f'No pose at {self.pairs[index][1].name} '
                                             f'({gap}/{self.max_gap} frames since last pose); '
                                             + ' | '.join(reasons[:1]))
        self.accept_frame(index, features, left, depth, points, pose, klt=frame)
        self.left, self.right, self.features, self.right_features = left, right, features, right_features
        self.depth, self.index = depth, index
        return self.packet(perf_counter() - begin, count, inliers, reprojection)

    def motion_to(self, following_features):
        points = triangulate_matches(self.features, self.right_features, self.pl, self.pr)
        paired = [m for m in match_orb(self.features[1], following_features[1], 3000)
                  if m.distance <= 50 and m.queryIdx in points]
        if len(paired) < 20:
            raise RuntimeError(f'Tracking lost at file {self.pairs[self.index+1][1].name}: '
                               f'{len(paired)} usable 3D-2D matches (need 20)')
        objects = [points[m.queryIdx] for m in paired]
        pixels = [following_features[0][m.trainIdx].pt for m in paired]
        transform, mask, errors = estimate_motion(objects, pixels, self.intrinsic)
        if mask.sum() < 20 or mask.mean() < .4:
            raise RuntimeError(f'Tracking lost at file {self.pairs[self.index+1][1].name}: '
                               f'{int(mask.sum())}/{len(mask)} pose inliers; need 20 and 40%')
        return objects, paired, transform, mask, errors

    def step(self):
        if self.index == self.end:
            raise RuntimeError('End of recording')
        if self.recovery:
            return self.step_with_recovery()
        begin = perf_counter()
        following, next_right = self.read_pair(self.index + 1)
        following_features = self.detect(following)
        if self.tracking_warning is None:
            try:
                objects, paired, transform, mask, errors = self.motion_to(following_features)
            except RuntimeError as error:
                if not self.continue_preview:
                    raise
                self.tracking_warning = str(error)
        next_right_features = self.detect(next_right)
        count, inliers, reprojection = 0, 0, None
        if self.tracking_warning is None:
            self.map_points, self.map_intensities = inlier_observations(
                objects, mask, self.pose, self.features[0], paired, self.left)
            if self.dense is not None:
                # The depth map belongs to the previous frame, so use its pose (as for sparse points).
                points, self.dense_intensities = depth_to_points(self.depth, self.left, self.intrinsic,
                                                                 self.dense_stride)
                self.dense_points = transform_points(points, self.pose)
            self.pose = accumulate_camera_pose(self.pose, transform)
            count, inliers, reprojection = len(paired), int(mask.sum()), float(np.median(errors[mask]))
        else:
            # Keep images advancing; the last good camera pose must not be reused as a new estimate.
            self.map_points = np.empty((0, 3))
            self.map_intensities = np.empty(0, np.uint8)
            self.dense_points = np.empty((0, 3))
            self.dense_intensities = np.empty(0, np.uint8)
        self.left, self.right, self.features = following, next_right, following_features
        # Per-frame depth needs no pose, so it is still shown in preview-only mode.
        self.depth = self.dense.depth(following, next_right) if self.dense else None
        self.right_features = next_right_features
        self.index += 1
        return self.packet(perf_counter() - begin, count, inliers, reprojection)
