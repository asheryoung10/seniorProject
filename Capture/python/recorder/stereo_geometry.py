"""Shared calibration validation and rectified image geometry."""
from dataclasses import dataclass
import logging

import numpy as np

from .config import STEREO_BASELINE_M as BASELINE_M

LEGACY_BASELINE_M = 0.10


def rectify_fit(cv, result):
    """Apply the rig spacing to an existing stereo fit and rebuild its depth geometry."""
    stereo = result["stereo"]
    rotation = np.array(stereo["rotation_left_to_right"], dtype=np.float64)
    fitted = np.array(stereo["fitted_translation_left_to_right_m"], dtype=np.float64)
    if rotation.shape != (3, 3) or fitted.shape != (3,) or not np.isfinite(rotation).all():
        raise ValueError("Invalid fitted stereo pose")
    norm = float(np.linalg.norm(fitted))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid fitted stereo translation")
    translation = fitted * (BASELINE_M / norm)
    left, right = (result[side] for side in ("left", "right"))
    left_k, left_d, right_k, right_d = (
        np.array(camera[key], dtype=np.float64) for camera in (left, right)
        for key in ("camera_matrix", "distortion_coefficients"))
    left_r, right_r, left_p, right_p, q, left_roi, right_roi = cv.stereoRectify(
        left_k, left_d, right_k, right_d, tuple(result["image_size"]), rotation, translation,
        flags=cv.CALIB_ZERO_DISPARITY, alpha=0)
    if not all(np.isfinite(array).all() for array in (left_r, right_r, left_p, right_p, q)):
        raise ValueError("Rectification failed. Collect more varied views")
    return {
        **result,
        "left": {**left, "rectification_matrix": left_r.tolist(), "projection_matrix": left_p.tolist(),
                 "valid_rectified_roi_xywh": list(left_roi)},
        "right": {**right, "rectification_matrix": right_r.tolist(), "projection_matrix": right_p.tolist(),
                  "valid_rectified_roi_xywh": list(right_roi)},
        "stereo": {**stereo, "baseline_m": BASELINE_M, "translation_left_to_right_m": translation.tolist(),
                   "disparity_to_depth_matrix": q.tolist()},
    }


def open_rectified_fit(cv, result, image_size, camera_indices, *, output_size=None):
    if result["stereo"]["baseline_m"] == LEGACY_BASELINE_M:
        result = rectify_fit(cv, result)
    return result, rectification_maps(cv, result, image_size, camera_indices, output_size=output_size)


def rectification_maps(cv, result, image_size, camera_indices, *, output_size=None):
    if result["format"] != "stereo_intrinsics_v1" or tuple(result["image_size"]) != image_size:
        raise ValueError("Calibration was saved for a different sensor size")
    if tuple(result[side]["camera_index"] for side in ("left", "right")) != camera_indices:
        raise ValueError("Calibration was saved for a different camera order")
    if result["stereo"]["baseline_m"] != BASELINE_M:
        raise ValueError(f"Calibration baseline differs from the {BASELINE_M * 100:.2f} cm rig")
    output_size = output_size or image_size
    maps = []
    for side in ("left", "right"):
        camera = result[side]
        matrix, distortion, rotation, projection = (
            np.array(camera[key], dtype=np.float64) for key in
            ("camera_matrix", "distortion_coefficients", "rectification_matrix", "projection_matrix"))
        if (matrix.shape != (3, 3) or distortion.shape not in ((4,), (5,), (8,), (12,), (14,))
                or rotation.shape != (3, 3) or projection.shape != (3, 4)
                or not all(np.isfinite(value).all() for value in (matrix, distortion, rotation, projection))
                or min(matrix[0, 0], matrix[1, 1], projection[0, 0], projection[1, 1]) <= 0):
            raise ValueError("Saved calibration contains invalid matrices")
        scaled = scale_projection(projection, image_size, output_size)
        maps.append(cv.initUndistortRectifyMap(matrix, distortion, rotation, scaled, output_size, cv.CV_16SC2))
    return maps


def scale_projection(projection, source_size, target_size):
    """Transform pixel-center coordinates and the projection into a resized view."""
    sx, sy = (target / source for target, source in zip(target_size, source_size))
    resize = np.array(((sx, 0, (sx - 1) / 2), (0, sy, (sy - 1) / 2), (0, 0, 1)))
    return resize @ projection


@dataclass(frozen=True)
class PinholeStereo:
    focal: tuple
    principal: tuple
    disparity_offset: float
    depth_factor: float

    @classmethod
    def from_result(cls, result, output_size):
        left, right = (scale_projection(np.asarray(result[side]["projection_matrix"]),
                                        result["image_size"], output_size) for side in ("left", "right"))
        depth_factor = left[0, 3] - right[0, 3]
        if depth_factor <= 0 or abs(left[1, 3] - right[1, 3]) > 1e-6:
            raise ValueError("Calibration requires a right camera with positive horizontal disparity")
        if not np.allclose(left[1], right[1], atol=1e-6) or not np.isclose(left[0, 0], right[0, 0]):
            raise ValueError("Rectified stereo projection matrices are incompatible")
        return cls((float(left[0, 0]), float(left[1, 1])), tuple(left[:2, 2]),
                   float(left[0, 2] - right[0, 2]), float(depth_factor))

    def depth(self, disparity):
        return self.depth_factor / (disparity - self.disparity_offset)


class CalibratedStereo:
    """Rectify the native sensor planes directly into a view-sized image."""

    def __init__(self, cv, result, image_size, camera_indices, output_size):
        self.cv = cv
        self.result, self.maps = open_rectified_fit(cv, result, image_size, camera_indices,
                                                     output_size=output_size)
        self.geometry = PinholeStereo.from_result(self.result, output_size)
        self.left_rotation = np.array(self.result["left"]["rectification_matrix"])
        self.image_size = image_size

    def rectify(self, planes):
        return tuple(self.cv.remap(plane, *maps, self.cv.INTER_LINEAR)
                     for plane, maps in zip(planes, self.maps))

    def valid_masks(self):
        native = np.full(self.image_size[::-1], 255, dtype=np.uint8)
        return tuple(mask == 255 for mask in self.rectify((native, native)))


def calibrated_stereo(entries, stereo, output_size):
    """Choose the newest fit that matches the live camera order and sensor mode."""
    from .calibration_files import read_json

    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Install python3-opencv for calibrated stereo") from error
    cv2.setNumThreads(1)
    for entry in entries:
        try:
            return CalibratedStereo(cv2, read_json(entry.result_path), stereo.luma_size,
                                    stereo.config.camera_indices, output_size)
        except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
            logging.warning("Skipping stereo calibration %s: %s", entry.result_path, error)
    raise RuntimeError("No fit matches both cameras and the sensor mode")
