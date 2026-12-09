"""Relative orientation and short-term inertial motion for the viewfinder."""

from math import cos, exp, hypot, sin

from .imu_calibration import STANDARD_GRAVITY

IDENTITY = (1.0, 0.0, 0.0, 0.0)
ZERO = (0.0, 0.0, 0.0)


def normalized(values):
    length = hypot(*values)
    return tuple(value / length for value in values)


def conjugate(q):
    w, x, y, z = q
    return (w, -x, -y, -z)


def multiply(a, b):
    w, x, y, z = a
    p, i, j, k = b
    return (w*p - x*i - y*j - z*k, w*i + x*p + y*k - z*j,
            w*j - x*k + y*p + z*i, w*k + x*j - y*i + z*p)


def rotate(q, vector):
    return multiply(multiply(q, (0.0, *vector)), conjugate(q))[1:]


class InertialPose:
    def __init__(self):
        self.orientation = self.origin = IDENTITY
        self.position = self.velocity = ZERO
        self.last_timestamp = None
        self.last_acceleration = None
        self.still_seconds = 0.0

    def reset(self):
        self.origin = conjugate(self.orientation)
        self.position = self.velocity = ZERO
        self.still_seconds = 0.0

    def update(self, timestamp, acceleration, gyro):
        """Integrate calibrated acceleration in m/s² and gyro in rad/s."""
        level = hypot(*acceleration)
        previous_acceleration = self.last_acceleration
        self.last_acceleration = acceleration
        if self.last_timestamp is None:
            if level < 0.5 * STANDARD_GRAVITY:
                return None
            x, y, z = normalized(acceleration)
            # Align the stationary accelerometer vector with world +Z.
            self.orientation = normalized((1 + z, y, -x, 0)) if z > -0.999999 else (0.0, 1.0, 0.0, 0.0)
            self.last_timestamp = timestamp
            return self.pose()

        dt = (timestamp - self.last_timestamp) / 1e9
        self.last_timestamp = timestamp
        if not 0 < dt <= 0.1:
            self.velocity = ZERO
            self.still_seconds = 0.0
            return self.pose()

        quiet = (hypot(*gyro) < 0.07 and abs(level - STANDARD_GRAVITY) < 0.22
                 and hypot(*(a - b for a, b in zip(acceleration, previous_acceleration))) < 0.16)
        self.still_seconds = self.still_seconds + dt if quiet else 0.0
        still = self.still_seconds >= 0.25
        corrected_rate = gyro
        gravity_direction = rotate(conjugate(self.orientation), (0.0, 0.0, 1.0))
        residual = hypot(*(a - g * STANDARD_GRAVITY for a, g in zip(acceleration, gravity_direction)))
        if still or residual < 0.32:
            x, y, z = normalized(acceleration)
            gx, gy, gz = gravity_direction
            # Avoid mistaking sideways acceleration for a change in tilt.
            error = (y*gz - z*gy, z*gx - x*gz, x*gy - y*gx)
            correction = 3.0 if still else 0.35
            corrected_rate = tuple(rate + correction * drift for rate, drift in zip(gyro, error))
        speed = hypot(*corrected_rate)
        if speed > 0:
            half_angle = speed * dt / 2
            delta = (cos(half_angle), *(axis * sin(half_angle) / speed for axis in corrected_rate))
            self.orientation = normalized(multiply(self.orientation, delta))

        if still:
            self.velocity = ZERO
        else:
            x, y, z = rotate(self.orientation, acceleration)
            linear = (x, y, z - STANDARD_GRAVITY)
            if hypot(*linear) < 0.16:
                linear = ZERO
            self.position = tuple(p + dt * (v + a * dt / 2)
                                  for p, v, a in zip(self.position, self.velocity, linear))
            # Leak velocity during motion to limit the effect of residual bias.
            decay = exp(-dt / 1.0)
            self.velocity = tuple(v * decay + a * dt for v, a in zip(self.velocity, linear))
        return self.pose()

    def pose(self):
        return (*multiply(self.origin, self.orientation), *rotate(self.origin, self.position))
