"""Incremental KITTI stereo VO session, independent of the GUI."""

from time import perf_counter

import cv2
import numpy as np

from dataset import KittiDataset
from features import detect_orb
from odometry import accumulate_camera_pose, estimate_motion, stereo_correspondences
from stereo import stereo_model_from_kitti_calibration
from sparse_map import inlier_observations


class StereoPlaybackSession:
    def __init__(self, root, sequence='00', start=0, frames=None):
        dataset = KittiDataset(root)
        seq = dataset.sequence(sequence)
        self.left_paths = dataset.left_image_paths(sequence)
        self.right_paths = dataset.right_image_paths(sequence)
        if [p.name for p in self.left_paths] != [p.name for p in self.right_paths]:
            raise ValueError('Left/right frame names do not match')
        if [p.stem for p in self.left_paths] != [f'{i:06d}' for i in range(len(self.left_paths))]:
            raise ValueError('Expected contiguous KITTI filenames starting at 000000')
        count = len(self.left_paths) - start if frames is None else frames
        if start < 0 or count < 2 or start + count > len(self.left_paths):
            raise ValueError('Select at least two frames within the sequence')
        self.start, self.end, self.index = start, start + count - 1, start
        self.sequence = sequence
        calibration = dataset.load_calibration(sequence)
        self.intrinsic = calibration['P0'][:, :3].copy()
        if not np.allclose(calibration['P0'][:, 3], 0) or not np.allclose(self.intrinsic, calibration['P1'][:, :3]):
            raise ValueError('Expected shared rectified KITTI P0/P1 intrinsics')
        self.model = stereo_model_from_kitti_calibration(calibration)
        self.left = self.read(self.left_paths[start])
        self.right = self.read(self.right_paths[start])
        if self.left.shape != self.right.shape:
            raise ValueError('Stereo image dimensions differ')
        self.features = detect_orb(self.left, 3000)
        self.right_features = detect_orb(self.right, 3000)
        self.pose = np.eye(4)
        self.map_points = np.empty((0, 3))
        self.map_intensities = np.empty(0, np.uint8)
        self.times = None
        times_file = seq.sequence_dir / 'times.txt'
        if times_file.is_file():
            times = np.loadtxt(times_file, ndmin=1)
            if times.shape != (len(self.left_paths),) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError('Invalid KITTI timestamps')
            self.times = times
        # Ground truth is isolated for display; step() never uses it.
        self.truth = None
        self.truth_warning = None
        if seq.poses_file is not None:
            try:
                rows = np.loadtxt(seq.poses_file, ndmin=2)
                if rows.shape != (len(self.left_paths), 12) or not np.isfinite(rows).all():
                    raise ValueError('Invalid ground-truth pose rows')
                poses = np.tile(np.eye(4), (len(rows), 1, 1))
                poses[:, :3, :] = rows.reshape(-1, 3, 4)
                self.truth = np.linalg.inv(poses[start]) @ poses[start:self.end + 1]
            except (OSError, ValueError) as error:
                self.truth_warning = str(error)

    @staticmethod
    def read(path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f'Cannot read {path}')
        return image

    def packet(self, elapsed=0., inliers=0, count=0, reprojection=None):
        offset = self.index - self.start
        timestamp = self.times[self.index] if self.times is not None else self.index * .1
        interval = (self.times[self.index] - self.times[self.index - 1]
                    if self.times is not None and self.index > self.start else .1)
        return dict(index=self.index, start=self.start, end=self.end,
                    left=self.left, right=self.right, keypoints=self.features[0],
                    right_keypoints=self.right_features[0],
                    intrinsic=self.intrinsic.copy(),
                    map_points_world=self.map_points, map_intensities=self.map_intensities,
                    pose=self.pose.copy(), truth=None if self.truth is None else self.truth[offset].copy(),
                    timestamp=float(timestamp), interval=float(interval), compute_ms=elapsed * 1000,
                    inliers=inliers, correspondences=count, reprojection=reprojection,
                    finished=self.index == self.end,
                    timing='KITTI timestamps' if self.times is not None else 'Assumed 10 FPS',
                    warning=self.truth_warning)

    def step(self):
        if self.index >= self.end:
            raise RuntimeError('End of sequence; reset to replay')
        begin = perf_counter()
        following = self.read(self.left_paths[self.index + 1])
        next_right = self.read(self.right_paths[self.index + 1])
        if following.shape != self.left.shape or next_right.shape != self.left.shape:
            raise RuntimeError('Image dimensions changed')
        next_features = detect_orb(following, 3000)
        points, pixels, paired = stereo_correspondences(
            self.features, self.right_features, next_features,
            self.model, self.intrinsic)
        if len(paired) < 30:
            raise RuntimeError('Tracking lost: fewer than 30 usable correspondences')
        transform, mask, errors = estimate_motion(points, pixels, self.intrinsic)
        if mask.sum() < 30 or mask.mean() < .3:
            raise RuntimeError('Tracking lost: insufficient PnP inliers')
        next_right_features = detect_orb(next_right, 3000)
        self.map_points, self.map_intensities = inlier_observations(
            points, mask, self.pose, self.features[0], paired, self.left)
        # Commit only successful steps. No fabricated pose is used on failure.
        self.pose = accumulate_camera_pose(self.pose, transform)
        self.index += 1
        self.left, self.right, self.features = following, next_right, next_features
        self.right_features = next_right_features
        return self.packet(perf_counter() - begin, int(mask.sum()), len(paired), float(np.median(errors[mask])))
