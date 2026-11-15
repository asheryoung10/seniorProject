from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StereoCameraModel:
    focal_length_px: float
    baseline_m: float
    principal_x: float
    principal_y: float


@dataclass(frozen=True)
class StereoDepthResult:
    matches: list[cv2.DMatch]
    filtered_matches: list[cv2.DMatch]
    disparities: np.ndarray
    depths_m: np.ndarray


def stereo_model_from_kitti_calibration(
    calibration: dict[str, np.ndarray],
    left_key: str = "P0",
    right_key: str = "P1",
) -> StereoCameraModel:
    """Build a simple rectified stereo model from KITTI projection matrices.

    KITTI projection matrices have the form:

        P = K [I | t]

    For a rectified stereo pair, both cameras share the same image plane. The
    horizontal offset encoded in P0 and P1 gives the stereo baseline. Once we
    know focal length f and baseline B, depth follows:

        Z = f * B / disparity
    """

    left_projection = calibration[left_key]
    right_projection = calibration[right_key]

    focal_length_px = float(left_projection[0, 0])
    principal_x = float(left_projection[0, 2])
    principal_y = float(left_projection[1, 2])

    left_tx = float(left_projection[0, 3] / left_projection[0, 0])
    right_tx = float(right_projection[0, 3] / right_projection[0, 0])
    baseline_m = abs(right_tx - left_tx)

    if focal_length_px <= 0:
        raise ValueError(f"Invalid focal length: {focal_length_px}")

    if baseline_m <= 0:
        raise ValueError(f"Invalid stereo baseline: {baseline_m}")

    return StereoCameraModel(
        focal_length_px=focal_length_px,
        baseline_m=baseline_m,
        principal_x=principal_x,
        principal_y=principal_y,
    )


def estimate_sparse_stereo_depth(
    left_keypoints: list[cv2.KeyPoint],
    right_keypoints: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    model: StereoCameraModel,
    max_vertical_error_px: float = 2.0,
    min_disparity_px: float = 1.0,
    max_disparity_px: float = 256.0,
) -> StereoDepthResult:
    """Filter left-right ORB matches and compute sparse depth.

    KITTI stereo images are rectified, so a correct left/right match should lie
    on nearly the same image row. Its disparity is:

        disparity = x_left - x_right

    Positive disparity means the point appears farther left in the right camera,
    which is expected for points in front of the stereo rig.
    """

    filtered_matches: list[cv2.DMatch] = []
    disparities: list[float] = []
    depths: list[float] = []

    for match in matches:
        left_point = left_keypoints[match.queryIdx].pt
        right_point = right_keypoints[match.trainIdx].pt

        dx = left_point[0] - right_point[0]
        dy = abs(left_point[1] - right_point[1])

        if dy > max_vertical_error_px:
            continue

        if dx < min_disparity_px or dx > max_disparity_px:
            continue

        depth_m = model.focal_length_px * model.baseline_m / dx

        filtered_matches.append(match)
        disparities.append(dx)
        depths.append(depth_m)

    return StereoDepthResult(
        matches=matches,
        filtered_matches=filtered_matches,
        disparities=np.asarray(disparities, dtype=np.float64),
        depths_m=np.asarray(depths, dtype=np.float64),
    )


def draw_depth_points(
    image: np.ndarray,
    keypoints: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    depths_m: np.ndarray,
    output_path: str,
) -> None:
    """Draw left-image feature points colored by sparse stereo depth."""

    color_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if len(depths_m) == 0:
        if not cv2.imwrite(output_path, color_image):
            raise RuntimeError(f"Failed to write {output_path}")
        return

    clipped_depths = np.clip(depths_m, 0.0, np.percentile(depths_m, 90))
    normalized = cv2.normalize(clipped_depths, None, 0, 255, cv2.NORM_MINMAX)
    colors = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_TURBO)

    for match, color in zip(matches, colors.reshape(-1, 3)):
        x, y = keypoints[match.queryIdx].pt
        bgr = tuple(int(channel) for channel in color)
        cv2.circle(color_image, (int(round(x)), int(round(y))), 4, bgr, -1)

    if not cv2.imwrite(output_path, color_image):
        raise RuntimeError(f"Failed to write {output_path}")
