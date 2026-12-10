"""Stereo calibration loading and rectification.

Supports:
  1. Capture's `stereo_intrinsics_v1` (`<calibration>/intrinsics.json`)
  2. `slamv3_stereo_calibration_v1` and SLAM.v2 `stereo_calibration.json`

The rectified left camera is the SLAM reference camera: poses and depth are expressed in it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

FORMAT = 'slamv3_stereo_calibration_v1'
CAPTURE_FORMAT = 'stereo_intrinsics_v1'


def _arr(value, shape=None) -> np.ndarray:
    a = np.asarray(value, float)
    return a.reshape(shape) if shape is not None else a


@dataclass
class CalibrationSource:
    """A calibration discovered on disk, described from its JSON header."""
    path: Path
    name: str
    kind: str
    image_size: tuple[int, int] | None = None
    baseline_m: float | None = None
    camera_indices: tuple[int, int] | None = None
    rms_px: float | None = None


def _resolve_calibration_file(path: Path) -> Path:
    path = Path(path)
    if path.is_dir():
        if (path / 'intrinsics.json').is_file():
            return path / 'intrinsics.json'
        if (path / 'stereo_calibration.json').is_file():
            return path / 'stereo_calibration.json'
    return path


def describe_calibration(path: Path) -> CalibrationSource | None:
    """Return a CalibrationSource for a folder or JSON file, or None if not a stereo calibration."""
    path = Path(path)
    target = _resolve_calibration_file(path)
    if not target.is_file() or target.suffix.lower() != '.json':
        return None
    try:
        d = json.loads(target.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    if d.get('format') == CAPTURE_FORMAT or ('left' in d and 'right' in d and 'stereo' in d):
        try:
            left, right, stereo = d['left'], d['right'], d['stereo']
            size = (int(d['image_size'][0]), int(d['image_size'][1]))
            baseline = float(stereo.get('baseline_m') or np.linalg.norm(stereo['translation_left_to_right_m']))
            cam_idx = (int(left['camera_index']), int(right['camera_index'])) if 'camera_index' in left and 'camera_index' in right else None
            rms = stereo.get('reprojection_rms_px')
            name = path.name if path.is_dir() else (target.parent.name if target.name == 'intrinsics.json' else target.stem)
            return CalibrationSource(target, name, CAPTURE_FORMAT, size, baseline, cam_idx, float(rms) if rms is not None else None)
        except (KeyError, TypeError, ValueError):
            return None
    if all(k in d for k in ('K_left', 'D_left', 'K_right', 'D_right', 'R_right_from_left', 'T_right_from_left_m', 'image_size')):
        try:
            size = (int(d['image_size'][0]), int(d['image_size'][1]))
            baseline = float(np.linalg.norm(_arr(d['T_right_from_left_m']).ravel()))
            name = path.name if path.is_dir() else (target.parent.name if target.name == 'stereo_calibration.json' else d.get('name', target.stem))
            return CalibrationSource(target, name, d.get('format', 'slamv3'), size, baseline)
        except (KeyError, TypeError, ValueError):
            return None
    return None


def discover_calibrations(root: Path) -> list[CalibrationSource]:
    """Find calibrations inside `root` (subfolders with intrinsics.json / stereo_calibration.json, or .json files)."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    direct = describe_calibration(root)
    if direct is not None:
        return [direct]
    found: list[CalibrationSource] = []
    try:
        entries = sorted(root.iterdir(), key=lambda p: p.name, reverse=True)
    except OSError:
        return []
    for entry in entries:
        if entry.name.startswith('.'):
            continue
        if entry.is_dir() or entry.suffix.lower() == '.json':
            src = describe_calibration(entry)
            if src is not None:
                found.append(src)
    return found


@dataclass
class StereoCalibration:
    image_size: tuple[int, int]                 # (width, height)
    K_left: np.ndarray
    D_left: np.ndarray
    K_right: np.ndarray
    D_right: np.ndarray
    R: np.ndarray                               # right from left
    T: np.ndarray                               # (3,) metres
    alpha: float = 0.4
    right_shift_px: float = 0.0
    row_fit: tuple[float, float, float] | None = None
    R_rect_left: np.ndarray | None = None
    R_rect_right: np.ndarray | None = None
    P_rect_left: np.ndarray | None = None
    P_rect_right: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)  # status, notes, provenance; saved as is
    name: str = ''

    def __post_init__(self):
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.T = np.asarray(self.T, float).ravel()
        if self.P_rect_left is None:
            self.rectify()

    # ---------- geometry ----------
    def rectify(self, alpha: float | None = None) -> 'StereoCalibration':
        """(Re)compute the rectification from K, D, R, T."""
        if alpha is not None:
            self.alpha = float(alpha)
        r1, r2, p1, p2, *_ = cv2.stereoRectify(self.K_left, self.D_left, self.K_right, self.D_right, self.image_size,
                                               self.R, self.T.reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=self.alpha)
        self.R_rect_left, self.R_rect_right, self.P_rect_left, self.P_rect_right = r1, r2, p1, p2
        return self

    @property
    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.T))

    @property
    def camera_indices(self) -> tuple[int, int] | None:
        idx = (self.metadata or {}).get('camera_indices')
        if isinstance(idx, (list, tuple)) and len(idx) == 2:
            return int(idx[0]), int(idx[1])
        return None

    @property
    def K_rect(self) -> np.ndarray:
        """Intrinsics of the rectified (SLAM reference) left camera."""
        return self.P_rect_left[:, :3].copy()

    @property
    def focal_baseline(self) -> float:
        """Signed P_right[0,3] (= -f * baseline along x in rectified coordinates)."""
        return float(self.P_rect_right[0, 3])

    def check(self) -> list[str]:
        """Problems that make the calibration unusable for horizontal stereo (empty list = fine)."""
        problems = []
        if not 0.02 < self.baseline_m < 1.0:
            problems.append(f'baseline {self.baseline_m:.3f} m is implausible')
        pl, pr = self.P_rect_left, self.P_rect_right
        if not np.allclose(pl[:, 3], 0) or abs(pr[1, 3]) > 1e-6 * abs(pr[0, 3]) or abs(pr[0, 3]) < 1e-9:
            problems.append('rectified projections do not describe a horizontal stereo pair')
        for side in ('left', 'right'):
            k = getattr(self, f'K_{side}')
            if min(k[0, 0], k[1, 1]) <= 0:
                problems.append(f'{side} focal length is not positive')
        return problems

    # ---------- files ----------
    @classmethod
    def from_dict(cls, d: dict, name: str = '') -> 'StereoCalibration':
        if d.get('format') == CAPTURE_FORMAT or ('left' in d and 'right' in d and 'stereo' in d):
            left, right, stereo = d['left'], d['right'], d['stereo']
            rect = all(k in left for k in ('rectification_matrix', 'projection_matrix')) and \
                   all(k in right for k in ('rectification_matrix', 'projection_matrix'))
            meta = {
                'source_format': d.get('format', CAPTURE_FORMAT),
                'checkerboard': d.get('checkerboard'),
                'accepted_pairs': d.get('accepted_pairs'),
                'fitted_pairs': d.get('fitted_pairs'),
                'left_reprojection_rms_px': left.get('reprojection_rms_px'),
                'right_reprojection_rms_px': right.get('reprojection_rms_px'),
                'stereo_reprojection_rms_px': stereo.get('reprojection_rms_px'),
                'fitted_baseline_m': stereo.get('fitted_baseline_m'),
                'baseline_m': stereo.get('baseline_m'),
            }
            if 'camera_index' in left and 'camera_index' in right:
                meta['camera_indices'] = [int(left['camera_index']), int(right['camera_index'])]
            return cls(
                image_size=tuple(d['image_size']),
                K_left=_arr(left['camera_matrix'], (3, 3)),
                D_left=_arr(left['distortion_coefficients']).ravel(),
                K_right=_arr(right['camera_matrix'], (3, 3)),
                D_right=_arr(right['distortion_coefficients']).ravel(),
                R=_arr(stereo['rotation_left_to_right'], (3, 3)),
                T=_arr(stereo['translation_left_to_right_m']).ravel(),
                alpha=0.0,
                right_shift_px=0.0,
                R_rect_left=_arr(left['rectification_matrix'], (3, 3)) if rect else None,
                R_rect_right=_arr(right['rectification_matrix'], (3, 3)) if rect else None,
                P_rect_left=_arr(left['projection_matrix'], (3, 4)) if rect else None,
                P_rect_right=_arr(right['projection_matrix'], (3, 4)) if rect else None,
                metadata={k: v for k, v in meta.items() if v is not None},
                name=d.get('name', name),
            )
        known = {'K_left', 'D_left', 'K_right', 'D_right', 'R_right_from_left', 'T_right_from_left_m', 'image_size',
                 'rectification_alpha', 'rectified_right_shift_px', 'rectified_right_row_fit', 'R_rect_left',
                 'R_rect_right', 'P_rect_left', 'P_rect_right', 'format', 'name'}
        if d.get('units', 'meters') != 'meters':
            raise ValueError('calibration translations must be in metres')
        rect = all(k in d for k in ('R_rect_left', 'R_rect_right', 'P_rect_left', 'P_rect_right'))
        meta = {k: v for k, v in d.items() if k not in known}
        if 'rectified_right_shift_field' in d:
            meta['ignored'] = 'rectified_right_shift_field (per-pixel offset map) is not used by SLAMV3; the constant offset is'
        return cls(image_size=tuple(d['image_size']), K_left=_arr(d['K_left'], (3, 3)), D_left=_arr(d['D_left']).ravel(),
                   K_right=_arr(d['K_right'], (3, 3)), D_right=_arr(d['D_right']).ravel(),
                   R=_arr(d['R_right_from_left'], (3, 3)), T=_arr(d['T_right_from_left_m']).ravel(),
                   alpha=float(d.get('rectification_alpha', 0.4)), right_shift_px=float(d.get('rectified_right_shift_px', 0.0)),
                   row_fit=tuple(d['rectified_right_row_fit']) if d.get('rectified_right_row_fit') else None,
                   R_rect_left=_arr(d['R_rect_left'], (3, 3)) if rect else None,
                   R_rect_right=_arr(d['R_rect_right'], (3, 3)) if rect else None,
                   P_rect_left=_arr(d['P_rect_left'], (3, 4)) if rect else None,
                   P_rect_right=_arr(d['P_rect_right'], (3, 4)) if rect else None,
                   metadata=meta, name=d.get('name', name))

    def to_dict(self) -> dict:
        d = dict(self.metadata)
        d.update(format=FORMAT, name=self.name, units='meters', input_image_state='raw', image_size=list(self.image_size),
                 K_left=self.K_left.tolist(), D_left=[self.D_left.tolist()], K_right=self.K_right.tolist(), D_right=[self.D_right.tolist()],
                 R_right_from_left=self.R.tolist(), T_right_from_left_m=self.T.reshape(3, 1).tolist(),
                 rectification_alpha=self.alpha, R_rect_left=self.R_rect_left.tolist(), R_rect_right=self.R_rect_right.tolist(),
                 P_rect_left=self.P_rect_left.tolist(), P_rect_right=self.P_rect_right.tolist(),
                 rectified_right_shift_px=round(float(self.right_shift_px), 4))
        if self.row_fit is not None:
            d['rectified_right_row_fit'] = list(self.row_fit)
        return d

    @classmethod
    def load(cls, path: Path | CalibrationSource) -> 'StereoCalibration':
        """Load a calibration JSON file, or a calibration folder (intrinsics.json / stereo_calibration.json)."""
        if isinstance(path, CalibrationSource):
            return cls.from_dict(json.loads(path.path.read_text()), path.name)
        path = Path(path)
        target = _resolve_calibration_file(path)
        name = target.parent.name if target.name in ('intrinsics.json', 'stereo_calibration.json') else target.stem
        return cls.from_dict(json.loads(target.read_text()), name)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + '\n')
        return path

    def copy(self) -> 'StereoCalibration':
        return StereoCalibration.from_dict(self.to_dict(), self.name)

    def summary(self) -> dict:
        return dict(name=self.name, baseline_cm=round(100 * self.baseline_m, 2), fx_left=round(float(self.K_left[0, 0]), 1),
                    rectified_f=round(float(self.P_rect_left[0, 0]), 1), offset_px=round(self.right_shift_px, 2),
                    row_fit=self.row_fit, alpha=self.alpha, status=self.metadata.get('status', ''),
                    camera_indices=self.camera_indices, rms_px=self.metadata.get('stereo_reprojection_rms_px'))


class Rectifier:
    """Undistorts and rectifies raw stereo pairs with one calibration.

    The disparity offset and the optional row correction are folded into the right camera's remap table, so each image
    is resampled exactly once. Pixels with no source (outside the raw image) are black and marked invalid.
    """

    def __init__(self, calibration: StereoCalibration):
        self.calibration = c = calibration
        w, h = c.image_size
        self.size = (w, h)
        lx, ly = cv2.initUndistortRectifyMap(c.K_left, c.D_left, c.R_rect_left, c.P_rect_left, self.size, cv2.CV_32FC1)
        rx, ry = cv2.initUndistortRectifyMap(c.K_right, c.D_right, c.R_rect_right, c.P_rect_right, self.size, cv2.CV_32FC1)
        if c.right_shift_px or c.row_fit is not None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            rows = yy.copy()
            if c.row_fit is not None:
                a, b, cc = c.row_fit
                rows = (yy - (a + b * (xx - w / 2) / (w / 2) + cc * (yy - h / 2) / (h / 2))).astype(np.float32)
            cols = (xx - c.right_shift_px).astype(np.float32)
            # corrected(x, y) = rectified_right(x - shift, rows(x, y)): compose the two lookups
            rx, ry = (cv2.remap(m, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1) for m in (rx, ry))
        self.maps = ((lx, ly), (rx, ry))
        self.valid_left = (lx >= 0) & (lx <= w - 1) & (ly >= 0) & (ly <= h - 1)
        self.valid_right = (rx >= 0) & (rx <= w - 1) & (ry >= 0) & (ry <= h - 1)
        self.P_left = c.P_rect_left.copy()
        self.P_right = c.P_rect_right.copy()
        self.K = c.K_rect

    def left(self, image: np.ndarray) -> np.ndarray:
        return cv2.remap(image, *self.maps[0], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def right(self, image: np.ndarray) -> np.ndarray:
        return cv2.remap(image, *self.maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def pair(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.left(left), self.right(right)
