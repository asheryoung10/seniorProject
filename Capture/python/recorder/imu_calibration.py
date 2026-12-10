"""Stationary calibration for the MPU-6050 in the rig's upright pose."""

from dataclasses import asdict, dataclass
import json
import logging
from math import hypot, isfinite
from statistics import fmean, pstdev

from .files import replace_json

STANDARD_GRAVITY = 9.80665
CALIBRATION_SAMPLES = 100


@dataclass(frozen=True)
class ImuCalibration:
    accel_bias: tuple[float, float, float]
    gyro_bias: tuple[float, float, float]

    @classmethod
    def from_data(cls, data):
        vectors = [tuple(data[key]) for key in ("accel_bias", "gyro_bias")]
        if any(len(vector) != 3 or any(not isfinite(value) for value in vector) for vector in vectors):
            raise ValueError("Invalid IMU calibration")
        return cls(*vectors)

    @classmethod
    def load(cls, path, config):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (data["version"], data["bus"], data["address"]) != (1, config.bus, config.address):
                raise ValueError("IMU calibration is for another sensor or version")
            return cls.from_data(data)
        except FileNotFoundError:
            return None
        except (OSError, KeyError, TypeError, ValueError) as error:
            logging.warning("Reading IMU calibration: %s", error)
            return None

    def save(self, path, config):
        replace_json(path, {"version": 1, "bus": config.bus, "address": config.address, **asdict(self)})

    def correct(self, acceleration, gyro):
        return (tuple(value - bias for value, bias in zip(acceleration, self.accel_bias)),
                tuple(value - bias for value, bias in zip(gyro, self.gyro_bias)))


def fit_upright(samples):
    """Return the calibration and an instruction if the window must be retried."""
    axes = list(zip(*samples))
    if hypot(*(pstdev(axis) for axis in axes[:3])) > 0.22 or hypot(*(pstdev(axis) for axis in axes[3:])) > 0.035:
        return None, "Motion detected. Keep the rig still."
    x, y, z, *gyro = map(fmean, axes)
    magnitude = hypot(x, y, z)
    if not 0.65 * STANDARD_GRAVITY < magnitude < 1.35 * STANDARD_GRAVITY or z < 0.85 * magnitude:
        return None, "Set the rig upright, with +Z up."
    return ImuCalibration((x, y, z - STANDARD_GRAVITY), tuple(gyro)), None
