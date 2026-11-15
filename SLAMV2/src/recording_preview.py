"""Raw stereo preview and sensor orientation only; no calibration or camera pose."""

import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from features import detect_orb


class RecordingPreviewSession:
    def __init__(self, root, sequence='stereo_export_2', start=0, frames=None):
        self.root = Path(root).expanduser().resolve()
        self.pairs, self.missing = [], 0
        seen = set()
        with (self.root / 'timestamps.csv').open(newline='') as stream:
            for row in csv.reader(stream):
                if len(row) != 3:
                    raise ValueError('Expected timestamp,left_path,right_path without header')
                left, right = self.root / row[1], self.root / row[2]
                if left.stem != right.stem or left.stem in seen:
                    raise ValueError('Mismatched or duplicate stereo pair')
                seen.add(left.stem)
                if left.is_file() and right.is_file():
                    self.pairs.append((int(row[0]), left, right))
                else:
                    self.missing += 1
        if len(self.pairs) < 2 or any(b[0] <= a[0] for a, b in zip(self.pairs, self.pairs[1:])):
            raise ValueError('Need timestamp-ordered stereo pairs')
        count = len(self.pairs) - start if frames is None else frames
        if start < 0 or count < 2 or start + count > len(self.pairs):
            raise ValueError('Requested frame range is outside the available recording')
        self.start, self.end, self.index = start, start + count - 1, start
        self.imu_times = np.empty(0, np.int64)
        self.quaternions = np.empty((0, 4))
        self.invalid_imu_rows = 0
        imu_file = self.root / 'quaternion.csv'
        if imu_file.is_file():
            with imu_file.open(newline='') as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != ['timestamp_ns', 'w', 'x', 'y', 'z']:
                    raise ValueError('Expected timestamp_ns,w,x,y,z quaternion columns')
                records = []
                for row in reader:
                    q = np.array([float(row[key]) for key in ['w', 'x', 'y', 'z']])
                    norm = np.linalg.norm(q)
                    if not np.isfinite(q).all() or norm < 1e-6 or abs(norm - 1) > .1:
                        self.invalid_imu_rows += 1
                        continue
                    records.append((int(row['timestamp_ns']), q / norm))
            self.imu_times = np.array([record[0] for record in records], np.int64)
            self.quaternions = np.array([record[1] for record in records], float).reshape(-1, 4)
            if np.any(np.diff(self.imu_times) <= 0):
                raise ValueError('Quaternion timestamps must be strictly increasing')
        self.size = None
        self.load_images()

    def load_images(self):
        images = [cv2.imread(str(path), 0) for path in self.pairs[self.index][1:]]
        if any(im is None for im in images) or images[0].shape != images[1].shape:
            raise RuntimeError('Unreadable images or unequal stereo dimensions')
        if self.size is not None and images[0].shape != self.size:
            raise RuntimeError('Image dimensions changed')
        self.size = images[0].shape
        self.left, self.right = images
        self.features = detect_orb(self.left, 3000)
        self.right_features = detect_orb(self.right, 3000)

    def sensor_orientation(self, timestamp):
        # No extrapolation: expose missing overlap rather than holding an old IMU value.
        if len(self.imu_times) < 2 or timestamp < self.imu_times[0] or timestamp > self.imu_times[-1]:
            return None, None
        index = min(int(np.searchsorted(self.imu_times, timestamp, side='right')) - 1, len(self.imu_times) - 2)
        t0, t1 = self.imu_times[index:index+2]
        if t1 - t0 > 100_000_000:
            return None, None
        a, b = self.quaternions[index:index+2].copy()
        dot = float(a @ b)
        if dot < 0:
            b, dot = -b, -dot
        fraction = float((timestamp - t0) / (t1 - t0))
        if dot > .9995:
            q = a + fraction * (b - a)
            q /= np.linalg.norm(q)
        else:
            theta = np.arccos(np.clip(dot, -1, 1))
            q = (np.sin((1 - fraction) * theta) * a + np.sin(fraction * theta) * b) / np.sin(theta)
        # Reference the first valid logged orientation, not an invented camera pose.
        change = 2 * np.degrees(np.arccos(np.clip(abs(self.quaternions[0] @ q), 0, 1)))
        return q, float(change)

    def packet(self, elapsed=0):
        timestamp = self.pairs[self.index][0]
        q, angle = self.sensor_orientation(timestamp)
        previous = self.index - 1 if self.index > self.start else self.index
        following = self.index if self.index > self.start else self.index + 1
        return dict(index=self.index, start=self.start, end=self.end,
                    source=str(self.root),
                    source_frame_id=int(self.pairs[self.index][1].stem),
                    left=self.left, right=self.right, keypoints=self.features[0],
                    right_keypoints=self.right_features[0], pose=None, truth=None,
                    timestamp=(timestamp - self.pairs[self.start][0]) / 1e9,
                    interval=(self.pairs[following][0] - self.pairs[previous][0]) / 1e9,
                    compute_ms=elapsed * 1000, inliers=0, correspondences=0, reprojection=None,
                    quaternion=None if q is None else q.tolist(), sensor_angle_deg=angle,
                    finished=self.index == self.end, timing='Recorded timestamps (ns assumed)',
                    warning='Raw images; no calibration or metric trajectory; quaternion is sensor orientation, not camera ground truth')

    def step(self):
        if self.index == self.end:
            raise RuntimeError('End of recording')
        begin = perf_counter()
        self.index += 1
        self.load_images()
        return self.packet(perf_counter() - begin)
