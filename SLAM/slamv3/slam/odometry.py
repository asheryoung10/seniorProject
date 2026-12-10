"""Stereo visual odometry with recovery (KLT front end).

For each new frame:
 1. Corners in the rectified left image get 3D points from the right image (StereoFeatures).
 2. The frame is posed by tracking the 3D corners of a recent keyframe into it with KLT and solving PnP. The most recent
    keyframe is tried first, then older ones ("bridged" when an older one works).
 3. If that fails, recent map points are matched by projection with a constant-velocity prediction ("local_map").
 4. Frames that still fail stay unposed. After `max_gap` such frames the segment ends; the next frame with enough
    stereo points starts a new segment with its own origin (identity pose). Loop closure can join segments later.
Poses are T_world_camera of the rectified left camera; each segment has its own world frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import FeatureParams, TrackingParams
from .features import StereoFeatures, StereoFrame, track
from .geometry import TrackingFailure, estimate_motion, transform_points
from .local_map import LocalMap, describe_corners


@dataclass
class FrameResult:
    index: int
    pose: np.ndarray | None
    segment: int | None
    state: str                       # tracking | bridged | local_map | new_segment | bridging | lost | initializing
    corners: int = 0
    stereo_points: int = 0
    tracks: int = 0
    inliers: int = 0
    reprojection_px: float | None = None
    message: str = ''
    # for display only
    image: np.ndarray | None = field(default=None, repr=False)
    inlier_pixels: np.ndarray | None = field(default=None, repr=False)
    outlier_pixels: np.ndarray | None = field(default=None, repr=False)
    stereo_pixels: np.ndarray | None = field(default=None, repr=False)


class VisualOdometry:
    def __init__(self, rectifier, features: FeatureParams, tracking: TrackingParams):
        self.rect = rectifier
        self.t = tracking
        self.K = rectifier.K
        self.size = rectifier.size
        self.stereo = StereoFeatures(rectifier.P_left, rectifier.P_right, features, tracking, rectifier.valid_left)
        self.local_map = LocalMap() if tracking.use_local_map else None
        self.references: deque = deque(maxlen=tracking.reference_frames)
        self.segment, self.active = 0, False
        self.pose: np.ndarray | None = None
        self.last_posed: int | None = None
        self.velocity = np.zeros(6)
        self.state = 'initializing'

    # ---------- public ----------
    def process(self, index: int, left_raw: np.ndarray, right_raw: np.ndarray) -> FrameResult:
        left, right = self.rect.pair(left_raw, right_raw)
        frame = self.stereo.prepare(left, right)
        result = FrameResult(index, None, None, self.state, corners=len(frame.corners), stereo_points=len(frame.points),
                             image=left, stereo_pixels=frame.corners[frame.point_index])
        pose, reasons = None, []
        if self.active:
            for ref in reversed(self.references):
                try:
                    transform, mask, errors, tracked = self._motion(ref['frame'], frame)
                except TrackingFailure as error:
                    reasons.append(f"from frame {ref['index']}: {error}")
                    continue
                pose = ref['pose'] @ np.linalg.inv(transform)
                self.state = 'tracking' if ref['index'] == index - 1 else 'bridged'
                self._fill(result, len(mask), mask, errors, tracked)
                break
            if pose is None and self.local_map is not None and len(self.local_map):
                try:
                    pose, mask, errors, pixels = self._track_local_map(index, frame)
                    self.state = 'local_map'
                    self._fill(result, len(mask), mask, errors, pixels)
                except TrackingFailure as error:
                    reasons.append(f'local map: {error}')
            if pose is None:
                gap = index - self.last_posed
                if gap > self.t.max_gap or not self.references:
                    self.active = False
                    self.references.clear()
                    self.state = 'lost'
                    result.message = f'segment {self.segment} ended after {gap} frames without a pose'
                else:
                    self.state = 'bridging'
                    result.message = reasons[0] if reasons else 'no pose'
        self._accept(index, frame, pose, result)
        result.state, result.segment = self.state, self.segment if result.pose is not None else None
        return result

    # ---------- internals ----------
    @staticmethod
    def _fill(result, tracks, mask, errors, pixels):
        result.tracks, result.inliers = int(tracks), int(mask.sum())
        result.reprojection_px = float(np.median(errors[mask]))
        result.inlier_pixels, result.outlier_pixels = pixels[mask], pixels[~mask]

    def _check(self, mask):
        if mask.sum() < self.t.min_inliers or mask.mean() < self.t.min_inlier_ratio:
            raise TrackingFailure(f'{int(mask.sum())}/{len(mask)} pose inliers; need {self.t.min_inliers} and {self.t.min_inlier_ratio:.0%}')

    def _motion(self, ref: StereoFrame, frame: StereoFrame):
        """PnP from the reference's 3D corners to their KLT tracks in `frame`: T_frame_ref, inliers, errors, pixels."""
        tracked, valid = track(ref.image, frame.image, ref.corners[ref.point_index], self.stereo.f.track_backtrack_px)
        if valid.sum() < self.t.min_inliers:
            raise TrackingFailure(f'{int(valid.sum())} usable 3D-2D tracks (need {self.t.min_inliers})')
        transform, mask, errors = estimate_motion(ref.points[valid], tracked[valid], self.K, self.t.pnp_reprojection_px)
        self._check(mask)
        return transform, mask, errors, tracked[valid]

    def _predicted(self, index):
        gap = index - self.last_posed
        motion = np.eye(4)
        motion[:3, :3] = cv2.Rodrigues(self.velocity[:3] * gap)[0]
        motion[:3, 3] = self.velocity[3:] * gap
        return self.pose @ motion, gap

    def _track_local_map(self, index: int, frame: StereoFrame):
        kept, descriptors = describe_corners(frame.image, frame.corners, np.arange(len(frame.corners)))
        positions = frame.corners[kept]
        predicted, gap = self._predicted(index)
        growth = 1 + .5 * (gap - 1)
        for scale in (growth, 3 * growth):       # constant velocity is rough on handheld video: narrow, then wide
            objects, pixels, used = self.local_map.match(positions, descriptors, predicted, self.K, self.size, scale)
            if len(objects) >= self.t.min_inliers:
                break
        if len(objects) < self.t.min_inliers:
            raise TrackingFailure(f'{len(objects)} local-map matches (need {self.t.min_inliers})')
        transform, mask, errors = estimate_motion(objects, pixels, self.K, self.t.pnp_reprojection_px)   # T_camera_world
        refined = self.local_map.match(positions, descriptors, np.linalg.inv(transform), self.K, self.size, .5)
        if len(refined[0]) >= self.t.min_inliers:
            try:
                candidate = estimate_motion(refined[0], refined[1], self.K, self.t.pnp_reprojection_px)
                if candidate[1].sum() >= mask.sum():
                    (objects, pixels, used), (transform, mask, errors) = refined, candidate
            except TrackingFailure:
                pass
        self._check(mask)
        self.local_map.mark_seen(used[mask], index)
        return np.linalg.inv(transform), mask, errors, pixels

    def _accept(self, index: int, frame: StereoFrame, pose: np.ndarray | None, result: FrameResult):
        if pose is None and not self.active:
            if len(frame.points) < self.t.min_init_points:
                self.state = 'initializing'
                result.message = f'waiting for a frame with >= {self.t.min_init_points} stereo points ({len(frame.points)} here)'
                return
            self.segment += 1
            self.active, pose, self.state = True, np.eye(4), 'new_segment'
            self.velocity = np.zeros(6)
            if self.local_map is not None:
                self.local_map.clear()
        if pose is None:
            return
        if self.state != 'new_segment' and self.last_posed is not None and self.pose is not None:
            step = np.linalg.inv(self.pose) @ pose
            self.velocity = np.r_[cv2.Rodrigues(step[:3, :3])[0].ravel(), step[:3, 3]] / (index - self.last_posed)
        self.pose, self.last_posed = pose, index
        result.pose = pose.copy()
        if len(frame.points) >= 20:
            self.references.append(dict(index=index, frame=frame, pose=pose))
            if self.local_map is not None:
                kept, descriptors = describe_corners(frame.image, frame.corners, frame.point_index)
                if len(kept):
                    lookup = {int(c): k for k, c in enumerate(frame.point_index)}
                    world = transform_points(frame.points[[lookup[int(c)] for c in kept]], pose)
                    self.local_map.add(world, descriptors, index)
        if self.local_map is not None:
            self.local_map.cull(index)
