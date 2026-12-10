"""Checkerboard observations, stereo calibration, and rectification."""
from dataclasses import dataclass

import numpy as np

from .stereo_geometry import BASELINE_M, LEGACY_BASELINE_M, open_rectified_fit, rectification_maps, rectify_fit

MIN_PAIRS = 8
TARGET_PAIRS = 20
FIT_PAIR_LIMIT = 24
COVERAGE_COLS, COVERAGE_ROWS = 8, 5
DISCOVERY_SEEDS = ((3, 3), (5, 4), (7, 5), (9, 6), (4, 4))


@dataclass(frozen=True)
class Board:
    corners: np.ndarray  # rows by columns by (x, y), in native image pixels

    @property
    def size(self):
        return self.corners.shape[1], self.corners.shape[0]


class BoardDetector:
    def __init__(self, cv):
        self.cv = cv
        self.seed = 0
        self.hint = None

    def find(self, image, size, *, discover=False):
        flags = self.cv.CALIB_CB_NORMALIZE_IMAGE
        if discover:
            found, points, meta = self.cv.findChessboardCornersSBWithMeta(
                image, size, flags | self.cv.CALIB_CB_LARGER)
            if not found or meta is None:
                return None
            rows, cols = meta.shape
        else:
            found, points = self.cv.findChessboardCornersSB(image, size, flags=flags)
            if not found:
                return None
            cols, rows = size
        corners = points.reshape(rows, cols, 2)
        if discover and rows > cols:
            corners = corners.transpose(1, 0, 2)
        return Board(np.ascontiguousarray(corners, dtype=np.float32))

    def pair(self, images, size=None):
        if size is not None:
            return tuple(self.find(image, size) for image in images)
        seed = self.hint or DISCOVERY_SEEDS[self.seed]
        boards = tuple(self.find(image, seed, discover=True) for image in images)
        sizes = [board.size for board in boards if board is not None]
        # Keep a full-size hit as the starting point, falling back to smaller
        # seeds when the target is turned, occluded, or swapped for another board.
        if sizes:
            self.hint = max(sizes, key=lambda shape: shape[0] * shape[1])
        else:
            self.hint = None
            self.seed = (self.seed + 1) % len(DISCOVERY_SEEDS)
        return boards


def grid_orders(corners):
    """Valid index orderings of the same physical grid."""
    for grid in (corners, corners.transpose(1, 0, 2)) if corners.shape[0] == corners.shape[1] else (corners,):
        yield grid
        yield grid[::-1]
        yield grid[:, ::-1]
        yield grid[::-1, ::-1]


def align_right(left, right):
    # The cameras are approximately parallel. Index reversals produce much
    # larger variations in disparity than the actual perspective difference.
    def disparity_variation(grid):
        disparity = (grid - left).reshape(-1, 2)
        return np.mean(np.square(disparity - disparity.mean(axis=0)))
    return np.ascontiguousarray(min(grid_orders(right), key=disparity_variation))


def paired_corners(boards, board_size, image_size):
    if len(boards) != 2 or any(board is None or board.size != board_size for board in boards):
        return None
    left, right = (np.ascontiguousarray(board.corners, dtype=np.float32) for board in boards)
    if not all(np.isfinite(grid).all() and (grid >= 2).all() and (grid < np.array(image_size) - 2).all()
               for grid in (left, right)):
        return None
    return left, align_right(left, right)


def sharp_board(cv, plane, board):
    grid = board.corners
    spacing = min(np.median(np.linalg.norm(np.diff(grid, axis=axis), axis=2)) for axis in (0, 1))
    if spacing < 8:
        return False
    points = grid.reshape(-1, 1, 2)
    for vertical in (False, True):
        (edge_width, dark, light, _), _ = cv.estimateChessboardSharpness(
            plane, board.size, points, vertical=vertical)
        if not (0 < edge_width <= 4 and light - dark >= 40):
            return False
    return True


def pose_signature(pair):
    height, width = pair[0].shape[:2]
    rows, cols = (np.array((0, (length - 1) // 2, length - 1)) for length in (height, width))
    return np.stack([grid[rows[:, None], cols[None, :]] for grid in pair])


def pose_orders(pair):
    return np.stack([pose_signature(grids) for grids in zip(*(grid_orders(grid) for grid in pair))])


class Observations:
    def __init__(self, board_size, image_size):
        self.board_size = board_size
        self.image_size = image_size
        self.pairs = []
        self.signatures = []
        self.coverage = np.zeros((2, COVERAGE_ROWS, COVERAGE_COLS), dtype=np.uint32)

    @property
    def coverage_percent(self):
        return tuple(round(np.count_nonzero(plane) * 100 / plane.size) for plane in self.coverage)

    def check(self, boards, *, automatic=False):
        pair = paired_corners(boards, self.board_size, self.image_size)
        if pair is None:
            return None, "Show the full board in both cameras"
        if self.signatures:
            threshold = 0.035 if automatic else 0.012
            threshold_sq = (threshold * np.hypot(*self.image_size)) ** 2
            differences = pose_orders(pair)[:, None] - self.signatures
            distance_sq = np.square(differences).sum(axis=-1).mean(axis=(2, 3, 4))
            if distance_sq.min() < threshold_sq:
                return None, "Similar pose. Move closer or tilt the board"
        return pair, ""

    def add(self, boards):
        pair, message = self.check(boards)
        if pair is not None:
            self.append(pair)
        return message

    def append(self, pair):
        cols, rows = self.board_size
        if any(grid.shape != (rows, cols, 2) or not np.isfinite(grid).all() for grid in pair):
            raise ValueError("Calibration pair has invalid corner data")
        self.pairs.append(pair)
        self.signatures.append(pose_signature(pair))
        width, height = self.image_size
        for coverage, corners in zip(self.coverage, pair):
            points = corners.reshape(-1, 2)
            x = np.clip((points[:, 0] * COVERAGE_COLS / width).astype(int), 0, COVERAGE_COLS - 1)
            y = np.clip((points[:, 1] * COVERAGE_ROWS / height).astype(int), 0, COVERAGE_ROWS - 1)
            coverage[y, x] += 1

    def diverse_indices(self, limit, *, start=0):
        if len(self.pairs) <= limit:
            return list(range(len(self.pairs)))
        chosen = []
        nearest = np.full(len(self.pairs), np.inf)
        signatures = np.array(self.signatures)
        index = start
        for _ in range(limit):
            chosen.append(index)
            differences = pose_orders(self.pairs[index])[:, None] - signatures
            distance_sq = np.square(differences).sum(axis=-1).mean(axis=(2, 3, 4)).min(axis=0)
            nearest = np.minimum(nearest, distance_sq)
            nearest[chosen] = -1
            index = int(nearest.argmax())
        return chosen


def stable_intrinsics(matrix, distortion, size):
    return (np.isfinite(matrix).all() and np.isfinite(distortion).all()
            and all(0.12 * size[0] < matrix[axis, axis] < 8 * size[0] for axis in (0, 1)))


def keep_inliers(indices, errors):
    errors = np.asarray(errors).reshape(len(indices), -1).max(axis=1)
    finite = errors[np.isfinite(errors)]
    if len(finite) < MIN_PAIRS:
        raise ValueError("Too few usable board poses")
    typical = np.median(finite)
    scatter = np.median(np.abs(finite - typical))
    limit = max(0.85, typical + 3.5 * max(scatter, 0.1))
    kept = [index for index, error in zip(indices, errors) if error <= limit]
    return kept if len(kept) >= MIN_PAIRS else indices


def fit_subset(cv, observations, target, indices, flags, linear_solver):
    size = observations.image_size
    criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 45, 1e-7)

    def points_for(used):
        objects = [target] * len(used)
        stereo = tuple([observations.pairs[index][side].reshape(-1, 1, 2) for index in used]
                       for side in (0, 1))
        return objects, stereo

    def fit_cameras(used):
        objects, stereo = points_for(used)
        return tuple(cv.calibrateCameraExtended(objects, points, size, None, None,
                                                 criteria=criteria, flags=flags | linear_solver)
                     for points in stereo)

    cameras = fit_cameras(indices)
    mono_errors = np.column_stack([camera[-1] for camera in cameras])
    reduced = keep_inliers(indices, mono_errors)
    if reduced != indices:
        indices = reduced
        cameras = fit_cameras(indices)

    def fit_stereo(used, cameras):
        if not all(stable_intrinsics(camera[1], camera[2], size) for camera in cameras):
            raise ValueError("Unstable focal length or distortion")
        objects, (left, right) = points_for(used)
        return cv.stereoCalibrateExtended(
            objects, left, right, *cameras[0][1:3], *cameras[1][1:3], size, None, None,
            criteria=criteria, flags=cv.CALIB_FIX_INTRINSIC | linear_solver)

    fit = fit_stereo(indices, cameras)
    reduced = keep_inliers(indices, fit[-1])
    if reduced != indices:
        indices = reduced
        cameras = fit_cameras(indices)
        fit = fit_stereo(indices, cameras)
    rms, left_k, left_d, right_k, right_d, rotation, measured_t = fit[:7]
    measured_m = float(np.linalg.norm(measured_t))
    if not all(np.isfinite(value).all() for value in (*fit[:7], measured_m)) or measured_m < 1e-6:
        raise ValueError("Stereo pose is numerically unstable")
    if rms > 3:
        raise ValueError(f"Stereo reprojection error is {rms:.1f} px")
    return indices, cameras[0][0], cameras[1][0], rms, left_k, left_d, right_k, right_d, rotation, measured_t, measured_m


def solve(cv, observations, square_cm, camera_indices):
    if not 0 < square_cm <= 99.99 or len(observations.pairs) < MIN_PAIRS:
        raise ValueError(f"Enter a positive tile size and collect at least {MIN_PAIRS} pairs")
    cols, rows = observations.board_size
    size = observations.image_size
    target = np.zeros((rows * cols, 3), np.float32)
    # Fit in board-tile units for conditioning. Conversion to meters is applied
    # once to the fitted stereo translation.
    row, col = np.indices((rows, cols))
    target[:, :2] = np.stack((col, row), axis=-1).reshape(-1, 2)
    attempts = (
        (observations.diverse_indices(FIT_PAIR_LIMIT), cv.CALIB_FIX_K3, cv.CALIB_USE_QR),
        (observations.diverse_indices(FIT_PAIR_LIMIT - 4, start=len(observations.pairs) - 1),
         cv.CALIB_FIX_K3 | cv.CALIB_FIX_K2 | cv.CALIB_ZERO_TANGENT_DIST, cv.CALIB_USE_QR),
    )
    failures = []
    for indices, flags, solver in attempts:
        try:
            fit = fit_subset(cv, observations, target, indices, flags, solver)
        except (ValueError, cv.error) as error:
            failures.append(str(error))
        else:
            break
    else:
        raise ValueError(" / ".join(failures))
    indices, rms_left, rms_right, rms, left_k, left_d, right_k, right_d, rotation, measured_t, measured_m = fit
    measured_t *= square_cm / 100
    measured_m *= square_cm / 100

    camera_data = {}
    for side, index, error, matrix, distortion in (
        ("left", camera_indices[0], rms_left, left_k, left_d),
        ("right", camera_indices[1], rms_right, right_k, right_d),
    ):
        camera_data[side] = {
            "camera_index": index,
            "camera_matrix": matrix.tolist(),
            "distortion_coefficients": distortion.ravel().tolist(),
            "reprojection_rms_px": error,
        }
    result = {
        "format": "stereo_intrinsics_v1",
        "image_size": list(size),
        "checkerboard": {"inner_columns": cols, "inner_rows": rows, "square_size_cm": square_cm},
        "accepted_pairs": len(observations.pairs),
        "fitted_pairs": len(indices),
        "fitted_pair_indices": [index + 1 for index in indices],
        **camera_data,
        "stereo": {
            "reprojection_rms_px": rms,
            "rotation_left_to_right": rotation.tolist(),
            "fitted_translation_left_to_right_m": measured_t.ravel().tolist(),
            "fitted_baseline_m": measured_m,
        },
    }
    result = rectify_fit(cv, result)
    return result, rectification_maps(cv, result, size, camera_indices)
