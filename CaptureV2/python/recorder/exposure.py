"""Shared shutter settings and the persisted exposure modes."""
from dataclasses import dataclass
from enum import IntEnum
import json
import logging

from .files import replace_json

MIN_EXPOSURE_US = 1
MAX_EXPOSURE_US = 3000
EXPOSURE_STEP_US = 100
MAX_PREVIEW_ZOOM = 10


class ExposureControl(IntEnum):
    SHUTTER = 0
    ZOOM_OUT = 1
    ZOOM_DEFAULT = 2
    ZOOM_IN = 3
    LAYOUT = 4
    SAVE = 5


EXPOSURE_BUTTONS = ("Zoom -", "1x", "Zoom +", "Layout", "Save")


@dataclass(frozen=True)
class ExposureSettings:
    manual: bool
    exposure_us: int
    recording_manual: bool | None = None

    @classmethod
    def load(cls, path, initial):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            manual, exposure = data["manual"], data["exposure_us"]
            recording_manual = data.get("recording_manual")
            if type(manual) is not bool or type(exposure) is not int:
                raise ValueError("invalid exposure setting")
            if recording_manual is not None and type(recording_manual) is not bool:
                raise ValueError("invalid recording exposure mode")
            if not MIN_EXPOSURE_US <= exposure <= MAX_EXPOSURE_US:
                raise ValueError("exposure setting out of range")
            return cls(manual, exposure, recording_manual)
        except FileNotFoundError:
            return cls(True, initial)
        except (OSError, KeyError, TypeError, ValueError) as error:
            logging.warning("Reading exposure settings: %s", error)
            return cls(True, initial)

    def save(self, path):
        replace_json(path, {"manual": self.manual, "exposure_us": self.exposure_us,
                            "recording_manual": self.recording_manual})


def scene_luma(plane):
    """Meter the central part of the sensor luma plane on a spatial grid."""
    height, width = plane.shape
    return float(plane[height // 8:height - height // 8:8,
                       width // 8:width - width // 8:8].mean())


def metered_exposure(exposure, left_luma, right_luma):
    """Meter both views together, retaining a single sensor gain and shutter."""
    level = max((left_luma + right_luma) / 2, 16)
    if abs(level - 112) <= 12:
        return exposure
    candidate = round(exposure * max(0.5, min(2.0, (112 / level) ** 1.5)))
    return min(MAX_EXPOSURE_US, max(MIN_EXPOSURE_US, candidate))
