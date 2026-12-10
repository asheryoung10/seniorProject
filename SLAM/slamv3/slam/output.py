"""A saved SLAM run: <recording>/slamOutput/<YYYY-mm-dd_HH-MM-SS>/

  run.json             what was run: recording, calibration name, settings, per-stage statistics and timings, notes
  calibration.json     the calibration used (a copy, so the run stays interpretable if the file changes later)
  trajectory.csv       every posed frame: frame,time_s,map_piece,state,r00..r22,tx,ty,tz  (T_world_camera of the
                       rectified left camera; map_piece 0 is the largest connected map, other pieces have unrelated origins)
  trajectory_tum.txt   map piece 0 in TUM format (time tx ty tz qx qy qz qw) for evo and other tools
  point_cloud.ply      dense cloud of map piece 0 (binary PLY, grey colours from the left camera)
  loops.csv            verified loop closures: frame_a,frame_b,inliers_ab,inliers_ba
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..calibration import StereoCalibration
from ..viewer.ply import read_ply, write_ply

POSE_COLUMNS = [f'r{i}{j}' for i in range(3) for j in range(3)] + ['tx', 'ty', 'tz']


def new_run_dir(output_root: Path) -> Path:
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    path = Path(output_root) / stamp
    n = 1
    while path.exists():
        path = Path(output_root) / f'{stamp}_{n}'
        n += 1
    return path


def _quaternion(R: np.ndarray) -> np.ndarray:
    """(qx, qy, qz, qw) of a rotation matrix."""
    rvec = cv2.Rodrigues(R)[0].ravel()
    angle = np.linalg.norm(rvec)
    axis = rvec / angle if angle > 1e-12 else np.array([1.0, 0, 0])
    return np.r_[axis * np.sin(angle / 2), np.cos(angle / 2)]


@dataclass
class Trajectory:
    frames: np.ndarray        # (N,) int
    times_s: np.ndarray       # (N,)
    pieces: np.ndarray        # (N,) int, 0 = largest map
    states: list[str]
    poses: np.ndarray         # (N, 4, 4) T_world_camera

    def piece(self, n: int = 0) -> 'Trajectory':
        m = self.pieces == n
        return Trajectory(self.frames[m], self.times_s[m], self.pieces[m], [s for s, k in zip(self.states, m) if k], self.poses[m])

    @property
    def centres(self) -> np.ndarray:
        return self.poses[:, :3, 3]

    def __len__(self):
        return len(self.frames)


@dataclass
class SlamRun:
    path: Path
    info: dict = field(default_factory=dict)

    # ---------- writing ----------
    @staticmethod
    def save(path: Path, info: dict, calibration: StereoCalibration, trajectory: Trajectory, loops: list[dict],
             cloud: tuple[np.ndarray, np.ndarray] | None) -> 'SlamRun':
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        calibration.save(path / 'calibration.json')
        with open(path / 'trajectory.csv', 'w', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['frame', 'time_s', 'map_piece', 'state'] + POSE_COLUMNS)
            for f, t, p, s, T in zip(trajectory.frames, trajectory.times_s, trajectory.pieces, trajectory.states, trajectory.poses):
                w.writerow([int(f), f'{t:.6f}', int(p), s] + [f'{v:.6f}' for v in np.r_[T[:3, :3].ravel(), T[:3, 3]]])
        main = trajectory.piece(0)
        with open(path / 'trajectory_tum.txt', 'w') as stream:
            stream.write('# time_s tx ty tz qx qy qz qw  (map piece 0, rectified left camera to world)\n')
            for t, T in zip(main.times_s, main.poses):
                stream.write(f'{t:.6f} ' + ' '.join(f'{v:.6f}' for v in np.r_[T[:3, 3], _quaternion(T[:3, :3])]) + '\n')
        with open(path / 'loops.csv', 'w', newline='') as stream:
            w = csv.writer(stream)
            w.writerow(['frame_a', 'frame_b', 'inliers_ab', 'inliers_ba'])
            for loop in loops:
                w.writerow([loop['a'], loop['b'], loop.get('inliers_ab', ''), loop.get('inliers_ba', '')])
        if cloud is not None and len(cloud[0]):
            write_ply(path / 'point_cloud.ply', *cloud)
        (path / 'run.json').write_text(json.dumps(info, indent=2, default=float) + '\n')
        return SlamRun(path, info)

    # ---------- reading ----------
    @classmethod
    def load(cls, path: Path) -> 'SlamRun':
        path = Path(path)
        return cls(path, json.loads((path / 'run.json').read_text()))

    @property
    def name(self) -> str:
        return self.path.name

    def calibration(self) -> StereoCalibration:
        return StereoCalibration.load(self.path / 'calibration.json')

    def trajectory(self) -> Trajectory:
        rows = list(csv.DictReader(open(self.path / 'trajectory.csv')))
        poses = np.tile(np.eye(4), (len(rows), 1, 1))
        for k, r in enumerate(rows):
            v = np.array([float(r[c]) for c in POSE_COLUMNS])
            poses[k, :3, :3] = v[:9].reshape(3, 3)
            poses[k, :3, 3] = v[9:]
        return Trajectory(np.array([int(r['frame']) for r in rows], int), np.array([float(r['time_s']) for r in rows]),
                          np.array([int(r['map_piece']) for r in rows], int), [r['state'] for r in rows], poses)

    def loops(self) -> list[tuple[int, int]]:
        f = self.path / 'loops.csv'
        return [(int(r['frame_a']), int(r['frame_b'])) for r in csv.DictReader(open(f))] if f.is_file() else []

    @property
    def cloud_file(self) -> Path | None:
        f = self.path / 'point_cloud.ply'
        return f if f.is_file() else None

    def cloud(self, max_points: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray] | None:
        if self.cloud_file is None:
            return None
        xyz, rgb = read_ply(self.cloud_file)
        if max_points is not None and len(xyz) > max_points:
            keep = np.sort(np.random.default_rng(seed).choice(len(xyz), max_points, replace=False))
            xyz, rgb = xyz[keep], rgb[keep]
        return xyz, rgb

    def summary(self) -> str:
        i = self.info
        s = i.get('stats', {})
        parts = [f"{s.get('posed_frames', '?')}/{i.get('frames', '?')} frames posed"]
        if 'loops' in s:
            parts.append(f"{s['loops']} loops")
        if 'cloud_points' in s:
            parts.append(f"{s['cloud_points']:,} points")
        if 'path_length_m' in s:
            parts.append(f"path {s['path_length_m']:.1f} m")
        return ' · '.join(parts)


def list_runs(recording_path: Path) -> list[SlamRun]:
    root = Path(recording_path) / 'slamOutput'
    if not root.is_dir():
        return []
    return [SlamRun.load(d) for d in sorted(root.iterdir(), reverse=True) if (d / 'run.json').is_file()]
