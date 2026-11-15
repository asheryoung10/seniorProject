"""Calibration targets with per-corner IDs, plus the raw stereo export reader.

A detection is (ids, pixels): integer corner IDs and an (N, 2) float32 array.
object_points(ids) returns the matching (N, 3) board coordinates in meters.
Left/right pairing always goes through common IDs, so ChArUco partial views and
full checkerboards share the same calibration code.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from calibration import align_right_corners, board_points


def parse_grid(text):
    columns, rows = (int(value) for value in text.lower().split('x'))
    return columns, rows


class CheckerboardTarget:
    """Full-board detection only. IDs are row-major inner-corner indices."""

    kind = 'checkerboard'

    def __init__(self, inner_corners, square_size_m):
        self.pattern = tuple(inner_corners)
        self.square_size_m = float(square_size_m)
        self.points = board_points(self.pattern, self.square_size_m)
        self.min_corners = len(self.points)

    def describe(self):
        return dict(kind=self.kind, inner_corners=list(self.pattern), square_size_m=self.square_size_m)

    def detect(self, image):
        found, corners = cv2.findChessboardCornersSB(image, self.pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            return None
        return np.arange(len(self.points)), corners.reshape(-1, 2).astype(np.float32)

    def object_points(self, ids):
        return self.points[np.asarray(ids)]

    def pair(self, left, right):
        """Reorder the right grid to the left grid (detector may rotate the board)."""
        aligned, _, error = align_right_corners(left[1].reshape(-1, 1, 2), right[1].reshape(-1, 1, 2),
                                                self.pattern)
        if error >= 10:
            return None
        return left[0], left[1], aligned.reshape(-1, 2)


class CharucoTarget:
    """ChArUco board: every corner is identified by its markers, so partial views count."""

    kind = 'charuco'

    def __init__(self, squares, square_size_m, marker_size_m, dictionary='DICT_5X5_100', min_corners=8):
        if not 0 < marker_size_m < square_size_m:
            raise ValueError('Marker size must be positive and smaller than the square size')
        self.squares = tuple(squares)
        self.square_size_m = float(square_size_m)
        self.marker_size_m = float(marker_size_m)
        self.dictionary_name = dictionary
        self.board = cv2.aruco.CharucoBoard(self.squares, self.square_size_m, self.marker_size_m,
                                            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.points = np.asarray(self.board.getChessboardCorners(), np.float32).reshape(-1, 3)
        self.min_corners = min_corners

    def describe(self):
        return dict(kind=self.kind, squares=list(self.squares), square_size_m=self.square_size_m,
                    marker_size_m=self.marker_size_m, dictionary=self.dictionary_name)

    def detect(self, image):
        corners, ids, _, _ = self.detector.detectBoard(image)
        if ids is None or len(ids) < self.min_corners:
            return None
        ids = ids.ravel().astype(int)
        # Collinear corners give a degenerate homography for calibration.
        if self.board.checkCharucoCornersCollinear(ids.reshape(-1, 1)):
            return None
        return ids, corners.reshape(-1, 2).astype(np.float32)

    def object_points(self, ids):
        return self.points[np.asarray(ids)]

    def pair(self, left, right):
        common, li, ri = np.intersect1d(left[0], right[0], return_indices=True)
        if len(common) < self.min_corners:
            return None
        return common, left[1][li], right[1][ri]


def add_target_arguments(parser):
    parser.add_argument('--target', choices=['checkerboard', 'charuco'], default='checkerboard')
    parser.add_argument('--inner-corners', default='4x4', help='checkerboard inner corners, columns x rows')
    parser.add_argument('--square-size-m', type=float, default=.0395,
                        help='caliper-measured printed square side')
    parser.add_argument('--charuco-squares', default='11x8', help='ChArUco squares, columns x rows')
    parser.add_argument('--marker-size-m', type=float, help='ChArUco marker side (measured)')
    parser.add_argument('--aruco-dictionary', default='DICT_5X5_100')


def target_from_args(args):
    if args.square_size_m <= 0:
        raise ValueError('Square size must be positive')
    if args.target == 'checkerboard':
        return CheckerboardTarget(parse_grid(args.inner_corners), args.square_size_m)
    if args.marker_size_m is None:
        raise ValueError('--marker-size-m is required for ChArUco')
    return CharucoTarget(parse_grid(args.charuco_squares), args.square_size_m, args.marker_size_m,
                         args.aruco_dictionary)


def read_stereo_export(root):
    """(timestamp_ns, left_path, right_path) for complete pairs; headerless CSV."""
    root = Path(root).expanduser().resolve()
    pairs, missing, seen = [], 0, set()
    with (root / 'timestamps.csv').open(newline='') as stream:
        for row in csv.reader(stream):
            if len(row) != 3:
                raise ValueError('Expected timestamp,left_path,right_path (no header)')
            left, right = root / row[1], root / row[2]
            if left.stem != right.stem or left.stem in seen:
                raise ValueError('Mismatched or duplicate stereo pair')
            seen.add(left.stem)
            if left.is_file() and right.is_file():
                pairs.append((int(row[0]), left, right))
            else:
                missing += 1
    if not pairs or any(b[0] <= a[0] for a, b in zip(pairs, pairs[1:])):
        raise ValueError('No pairs or non-increasing timestamps')
    return pairs, missing
