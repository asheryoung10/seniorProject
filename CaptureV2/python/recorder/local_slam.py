"""In-memory stereo landmark tracking, IMU rotation prior, and the Local SLAM UI."""
from collections import deque
from dataclasses import dataclass
import logging
import math
from threading import Thread
import time

from .config import PREVIEW_STREAM_SIZE, STEREO_BASELINE_M
from .live_preview import LivePreview
from .imu import Imu
from .stereo import Stereo

FRAME_SIZE = PREVIEW_STREAM_SIZE
LEFT_FRAME_BYTES = math.prod(FRAME_SIZE) * 3
FRAME_BYTES = LEFT_FRAME_BYTES + math.prod(FRAME_SIZE)
SLAM_FPS = 10
MIN_TRACKS = 14
MIN_LANDMARKS = 22
IMU_AGE_NS = 150_000_000
STILL_NS = 700_000_000
INITIALIZING, HOLD_STILL, READY, TRACKING, LOST = range(5)

# Camera axes (right, down, forward) expressed in the IMU's mounted axes.
CAMERA_IN_IMU = ((0, 0, -1), (1, 0, 0), (0, -1, 0))
CUBE_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
              (0, 4), (1, 5), (2, 6), (3, 7))
CUBE_FACES = ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
              (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0))


@dataclass(frozen=True)
class SlamCalibration:
    baseline_m: float = STEREO_BASELINE_M
    horizontal_fov_deg: float = 72

    @property
    def focal(self):
        return FRAME_SIZE[0] / (2 * math.tan(math.radians(self.horizontal_fov_deg / 2)))


@dataclass
class Features:
    pixels: object
    descriptors: object


@dataclass
class Keyframe:
    pixels: object
    descriptors: object
    points: object
    center: object
    rotation: object


class FeatureDetector:
    """Harris corners with a deterministic, rotation-normalized binary descriptor."""

    def __init__(self, np):
        self.np = np
        rng = np.random.default_rng(9281)
        y, x = np.mgrid[-8:9, -8:9]
        circle = x*x + y*y <= 64
        self.patch_x, self.patch_y = x[circle], y[circle]
        indices = rng.choice(len(self.patch_x), (2, 128))
        self.pattern_x = self.patch_x[indices].reshape(-1)
        self.pattern_y = self.patch_y[indices].reshape(-1)
        self.popcount = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)

    def box_sum(self, image):
        np = self.np
        integral = np.pad(image, ((3, 2), (3, 2))).cumsum(0).cumsum(1)
        return integral[5:, 5:] - integral[:-5, 5:] - integral[5:, :-5] + integral[:-5, :-5]

    def extract(self, frame):
        np = self.np
        value = frame.astype(np.float32)
        gx = np.roll(value, -1, axis=1) - np.roll(value, 1, axis=1)
        gy = np.roll(value, -1, axis=0) - np.roll(value, 1, axis=0)
        xx, yy, xy = self.box_sum(gx*gx), self.box_sum(gy*gy), self.box_sum(gx*gy)
        response = xx*yy - xy*xy - 0.045 * (xx + yy)**2
        response[:12] = response[-12:] = 0
        response[:, :12] = response[:, -12:] = 0
        # Keep maxima across the image so a single textured object does not dominate the pose.
        candidates = np.argwhere(response > max(float(response.max()) * 0.0005, 65_000))
        if len(candidates) == 0:
            return Features(np.empty((0, 2)), np.empty((0, 16), dtype=np.uint8))
        scores = response[candidates[:, 0], candidates[:, 1]]
        available = np.ones(frame.shape, dtype=bool)
        corners = []
        for y, x in candidates[np.argsort(scores)[::-1]]:
            if available[y, x]:
                corners.append((x, y))
                available[y-5:y+6, x-5:x+6] = False
                if len(corners) == 280:
                    break
        pixels = np.asarray(corners)
        x, y = pixels.T
        patch = value[y[:, None] + self.patch_y, x[:, None] + self.patch_x]
        # A separable small stencil avoids dispatching BLAS threads for this dot product.
        angle = np.arctan2((patch * self.patch_y).sum(axis=1), (patch * self.patch_x).sum(axis=1))
        sn, cs = np.sin(angle[:, None]), np.cos(angle[:, None])
        px = np.rint(self.pattern_x * cs - self.pattern_y * sn).astype(np.intp)
        py = np.rint(self.pattern_x * sn + self.pattern_y * cs).astype(np.intp)
        samples = frame[y[:, None] + py, x[:, None] + px]
        return Features(pixels.astype(np.float64),
                        np.packbits(samples[:, :128] < samples[:, 128:], axis=1))

    def match(self, first, second, allowed=None):
        np = self.np
        if not len(first.descriptors) or len(second.descriptors) < 2:
            empty = np.empty(0, dtype=np.intp)
            return empty, empty
        xor = first.descriptors[:, None, :] ^ second.descriptors[None, :, :]
        hamming = np.bitwise_count(xor) if hasattr(np, "bitwise_count") else self.popcount[xor]
        costs = hamming.sum(axis=2, dtype=np.int16)
        if allowed is not None:
            costs[~allowed] = 129
        nearest = costs.argmin(axis=1)
        best = costs[np.arange(len(costs)), nearest]
        runner_up = np.partition(costs, 1, axis=1)[:, 1]
        mutual = costs.argmin(axis=0)[nearest] == np.arange(len(costs))
        indexes = np.flatnonzero(mutual & (best < 49) & (best < 0.86 * runner_up))
        return indexes, nearest[indexes]


def quaternion_rotation(q, np):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    return np.array(((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)),
                     (2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)),
                     (2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))))


def rotation_step(vector, np):
    x, y, z = vector
    length = float(np.linalg.norm(vector))
    k = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    if length < 1e-8:
        return np.eye(3) + k
    return np.eye(3) + (math.sin(length) / length) * k + ((1 - math.cos(length)) / length**2) * (k @ k)


class StereoMap:
    """A bounded local landmark map in the coordinates of the first stereo pair."""

    def __init__(self, calibration, np, geometry=None):
        self.np = np
        self.calibration = calibration
        self.detector = FeatureDetector(np)
        self.geometry = geometry
        self.focals = np.asarray(geometry.focal if geometry else (calibration.focal,) * 2)
        self.focal = self.focals[0]
        self.principal = np.asarray(geometry.principal) if geometry else np.asarray(FRAME_SIZE) / 2 - 0.5
        self.alignment = None
        self.stereo_pose = None
        self.disparity_sign = 1
        self.rng = np.random.default_rng(41)
        self.origin = None
        self.keyframes = deque(maxlen=7)
        self.rotation = np.eye(3)
        self.center = np.zeros(3)
        self.imu_rotation = None
        self.lost_frames = 0

    def alignment_terms(self, pixels):
        np = self.np
        centered = (pixels - self.principal) / np.asarray(FRAME_SIZE)
        return np.column_stack((np.ones(len(pixels)), centered))

    def estimate_alignment(self, left_pixels, right_pixels):
        np = self.np
        if len(left_pixels) < MIN_LANDMARKS:
            return None
        data = self.alignment_terms(left_pixels)
        dy = right_pixels[:, 1] - left_pixels[:, 1]
        best = np.abs(dy - np.median(dy)) < 3
        for _ in range(32):
            index = self.rng.choice(len(data), 3, replace=False)
            if abs(np.linalg.det(data[index])) < 0.01:
                continue
            guess = np.linalg.solve(data[index], dy[index])
            if np.max(np.abs(guess)) > 32:
                continue
            inliers = np.abs(data @ guess - dy) < 2.5
            if inliers.sum() > best.sum():
                best = inliers
        if best.sum() < MIN_LANDMARKS:
            return None
        fit = np.linalg.lstsq(data[best], dy[best], rcond=None)[0]
        return fit if np.max(np.abs(fit)) <= 32 else None

    def rays(self, pixels):
        return self.np.column_stack(((pixels - self.principal) / self.focals,
                                     self.np.ones(len(pixels))))

    def triangulate(self, left, right, rotation, center):
        np = self.np
        right_in_left = right @ rotation
        aa = np.einsum("ij,ij->i", left, left)
        bb = np.einsum("ij,ij->i", right_in_left, right_in_left)
        ab = np.einsum("ij,ij->i", left, right_in_left)
        ac, bc = left @ center, right_in_left @ center
        denominator = aa * bb - ab**2
        scale = (bb * ac - ab * bc) / np.maximum(denominator, 1e-9)
        points = left * scale[:, None]
        other = (points - center) @ rotation.T
        projected = other[:, :2] / np.maximum(other[:, 2:], 0.02)
        valid = ((denominator > 0.00007) & (scale > 0.15) & (scale < 12)
                 & (other[:, 2] > 0.15)
                 & (np.linalg.norm(projected - right[:, :2], axis=1) < 4 / self.focal))
        return points, valid

    def estimate_stereo_pose(self, left, right):
        """Fit a near-parallel stereo pose and retain only well-triangulated solutions."""
        np = self.np
        if len(left) < MIN_LANDMARKS + 6:
            return None
        a, b = self.rays(left), self.rays(right)
        terms = (b[:, :, None] * a[:, None, :]).reshape(-1, 9)
        best = None
        for _ in range(48):
            chosen = self.rng.choice(len(a), 8, replace=False)
            _, singular, basis = np.linalg.svd(terms[chosen])
            if singular[-1] < 0.0001:
                continue
            essential = basis[-1].reshape(3, 3)
            ea, etb = a @ essential.T, b @ essential
            denom = (ea[:, :2]**2 + etb[:, :2]**2).sum(axis=1)
            inliers = np.abs((b * ea).sum(axis=1)) < 1.7 / self.focal * np.sqrt(denom)
            count = int(inliers.sum())
            if count < MIN_LANDMARKS + 4 or (best is not None and count <= best.sum()):
                continue
            best = inliers
        if best is None:
            return None
        essential = np.linalg.svd(terms[best], full_matrices=False)[2][-1].reshape(3, 3)
        u, _, vt = np.linalg.svd(essential)
        if np.linalg.det(u @ vt) < 0:
            vt[-1] *= -1
        swap = np.array(((0, -1, 0), (1, 0, 0), (0, 0, 1)))
        solution = None
        largest = 0
        for quarter in (swap, swap.T):
            rotation = u @ quarter @ vt
            if np.trace(rotation) < 2.94:
                continue
            for sign in (-1, 1):
                center = -rotation.T @ u[:, 2] * self.calibration.baseline_m * sign
                if abs(center[0]) < 0.88 * self.calibration.baseline_m:
                    continue
                _, valid = self.triangulate(a[best], b[best], rotation, center)
                count = int(valid.sum())
                if count > largest and count >= max(MIN_LANDMARKS, 0.7 * best.sum()):
                    solution, largest = (rotation, center, essential), count
        return solution

    def landmark_matches(self, left, right_frame):
        np = self.np
        right = self.detector.extract(right_frame)
        disparity = left.pixels[:, None, 0] - right.pixels[None, :, 0]
        dy = right.pixels[None, :, 1] - left.pixels[:, None, 1]
        if self.geometry:
            # The fit already supplies the stereo pose. Rectified counterparts
            # share a scanline and their disparity gives metric depth.
            corrected = disparity - self.geometry.disparity_offset
            scale = self.geometry.depth_factor
            allowed = (np.abs(dy) < 2.5) & (corrected > scale / 12) & (corrected < scale / 0.15)
            a, b = self.detector.match(left, right, allowed)
            z = self.geometry.depth(disparity[a, b])
            return self.rays(left.pixels[a]) * z[:, None], a
        if self.stereo_pose is None and self.alignment is None:
            a, b = self.detector.match(left, right, (np.abs(disparity) < 120) & (np.abs(dy) < 22))
            self.stereo_pose = self.estimate_stereo_pose(left.pixels[a], right.pixels[b])
            if self.stereo_pose is None:
                horizontal = disparity[a, b]
                vertical = dy[a, b]
                if len(vertical) < MIN_LANDMARKS:
                    return None
                consistent = np.abs(vertical - np.median(vertical)) < 5
                across = horizontal[consistent]
                if len(across) < MIN_LANDMARKS:
                    return None
                self.disparity_sign = -1 if np.median(across) < 0 else 1
                usable = consistent & (horizontal * self.disparity_sign > 0.9)
                self.alignment = self.estimate_alignment(left.pixels[a[usable]], right.pixels[b[usable]])
                if self.alignment is None:
                    return None

        if self.stereo_pose is not None:
            rotation, center, essential = self.stereo_pose
            left_rays, right_rays = self.rays(left.pixels), self.rays(right.pixels)
            lines = left_rays @ essential.T
            epipolar = np.abs(lines @ right_rays.T)
            allowed = ((epipolar < 3 / self.focal * np.linalg.norm(lines[:, :2], axis=1)[:, None])
                       & (np.abs(disparity) < 120))
            a, b = self.detector.match(left, right, allowed)
            points, valid = self.triangulate(left_rays[a], right_rays[b], rotation, center)
            points, a = points[valid], a[valid]
        else:
            signed = disparity * self.disparity_sign
            offset = (self.alignment_terms(left.pixels) @ self.alignment)[:, None]
            allowed = (signed > 0.9) & (signed < 100) & (np.abs(dy - offset) < 4)
            a, b = self.detector.match(left, right, allowed)
            z = self.focal * self.calibration.baseline_m / signed[a, b]
            points = self.rays(left.pixels[a]) * z[:, None]
        return points, a

    def landmarks(self, left, right_frame):
        match = self.landmark_matches(left, right_frame)
        if match is None:
            return None
        points, a = match
        if len(a) < MIN_LANDMARKS or self.np.any(left.pixels[a].std(axis=0) < (15, 10)):
            if self.origin is None:
                self.stereo_pose = self.alignment = None
            return None
        world = points @ self.rotation + self.center
        return Keyframe(left.pixels[a], left.descriptors[a], world, self.center.copy(), self.rotation.copy())

    def set_origin(self, seed, attitude):
        self.origin = seed
        self.imu_rotation = attitude

    def project(self, points, rotation=None, center=None):
        rotation = self.rotation if rotation is None else rotation
        center = self.center if center is None else center
        camera = (points - center) @ rotation.T
        near_z = self.np.maximum(camera[:, 2:], 0.02)
        return self.focals * camera[:, :2] / near_z + self.principal, camera

    def fit_pose(self, points, pixels, rotation, center):
        """Robust 3D-to-2D refinement from a nearby visual/inertial pose."""
        np = self.np
        translation = -rotation @ center
        for _ in range(10):
            camera = points @ rotation.T + translation
            in_front = camera[:, 2] > 0.07
            if in_front.sum() < MIN_TRACKS:
                return None
            camera = camera[in_front]
            z = camera[:, 2]
            normalized = camera[:, :2] / z[:, None]
            error = pixels[in_front] - self.principal - self.focals * normalized
            length = np.linalg.norm(error, axis=1)
            scale = min(12, max(3, 2 * float(np.median(length))))
            weights = 1 / np.maximum(1, (length / scale)**2)
            zeros = np.zeros(len(camera))
            dx = np.column_stack((1 / z, zeros, -normalized[:, 0] / z)) * self.focals[0]
            dy = np.column_stack((zeros, 1 / z, -normalized[:, 1] / z)) * self.focals[1]
            gx = np.column_stack((np.cross(camera, dx), dx))
            gy = np.column_stack((np.cross(camera, dy), dy))
            jacobian = np.concatenate((gx, gy)) * np.tile(weights, 2)[:, None]
            residual = (error.T * weights).ravel()
            step = np.linalg.lstsq(jacobian, residual, rcond=None)[0]
            if not np.all(np.isfinite(step)) or np.linalg.norm(step) > 1.0:
                return None
            turn = rotation_step(step[:3], np)
            rotation = turn @ rotation
            translation = turn @ translation + step[3:]
            if np.linalg.norm(step) < 0.0001:
                break
        center = -rotation.T @ translation
        projection, camera = self.project(points, rotation, center)
        inlier = (np.linalg.norm(projection - pixels, axis=1) < 4) & (camera[:, 2] > 0.07)
        count = int(inlier.sum())
        if count < max(MIN_TRACKS, 0.42 * len(points)) or np.any(pixels[inlier].std(axis=0) < (12, 8)):
            return None
        return rotation, center, count

    def track(self, left, right_frame, attitude):
        np = self.np
        prediction = self.rotation
        if attitude is not None and self.imu_rotation is not None:
            prediction = attitude.T @ self.imu_rotation @ self.rotation
        best = None
        references = [*reversed(self.keyframes), self.origin]
        for keyframe in references:
            a, b = self.detector.match(keyframe, left)
            if len(a) < MIN_TRACKS:
                continue
            guesses = [(prediction, self.center)]
            if self.lost_frames:
                guesses.append((keyframe.rotation, keyframe.center))
            elif self.imu_rotation is not None:
                guesses.append((self.rotation, self.center))
            for rotation, center in guesses:
                pose = self.fit_pose(keyframe.points[a], left.pixels[b], rotation, center)
                if pose is not None:
                    travel = np.linalg.norm(pose[1] - self.center)
                    if travel <= (0.38 if not self.lost_frames else 2.0) and (best is None or pose[2] > best[2]):
                        best = pose
                    break
            if best is not None and best[2] >= 32:
                break
        if best is None:
            self.lost_frames += 1
            return 0
        self.rotation, self.center, inliers = best
        self.imu_rotation = attitude
        self.lost_frames = 0
        last = self.keyframes[-1] if self.keyframes else self.origin
        distance = np.linalg.norm(self.center - last.center)
        change = np.trace(self.rotation @ last.rotation.T)
        if inliers >= MIN_TRACKS + 3 and (distance > 0.16 or change < 2.89):
            fresh = self.landmarks(left, right_frame)
            if fresh is not None:
                self.keyframes.append(fresh)
        return inliers


class AttitudeSamples:
    """Collect timestamped DMP quaternions independently of stereo processing."""

    def __init__(self, config, stop):
        self.config = config
        self.stop = stop
        self.samples = deque(maxlen=120)
        self.error = None
        self.thread = Thread(target=self.capture, name="slam-imu", daemon=True)

    def capture(self):
        try:
            with Imu(self.config) as imu:
                imu.start()
                while not self.stop.is_set():
                    sample = imu.read(self.stop)
                    if sample is not None:
                        self.samples.append(sample)
        except Exception as error:
            self.error = error

    def at(self, timestamp, np):
        if self.error is not None:
            raise RuntimeError(f"SLAM IMU: {self.error}") from self.error
        samples = self.samples.copy()
        if not samples:
            return None
        first_time, first_q = min(samples, key=lambda sample: abs(sample[0] - timestamp))
        if abs(first_time - timestamp) > IMU_AGE_NS:
            return None
        if samples[0][0] < timestamp < samples[-1][0]:
            for second_time, second_q in samples:
                if second_time >= timestamp:
                    a, b = np.asarray(first_q), np.asarray(second_q)
                    if second_time > first_time:
                        fraction = (timestamp - first_time) / (second_time - first_time)
                        first_q = (1 - fraction) * a + fraction * (-b if a @ b < 0 else b)
                    break
                first_time, first_q = second_time, second_q
        return quaternion_rotation(first_q, np) @ np.asarray(CAMERA_IN_IMU)


def draw_cube(left, tracker):
    from PIL import Image, ImageDraw

    np = tracker.np
    image = Image.fromarray(left).convert("RGB")
    # The first calibrated camera pose defines a fixed cube in the local world.
    vertices = np.asarray(((-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                           (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1))) * 0.18
    vertices[:, 2] += 0.78
    pixels, camera = tracker.project(vertices)
    draw = ImageDraw.Draw(image, "RGBA")
    if np.all(camera[:, 2] > 0.06):
        depth = camera[:, 2]
        points = [tuple(point) for point in pixels.clip(-2000, 2000)]
        for face in sorted(CUBE_FACES, key=lambda face: sum(depth[i] for i in face), reverse=True):
            draw.polygon([points[i] for i in face], fill=(20, 170, 139, 62))
    for a, b in CUBE_EDGES:
        point_a, point_b = camera[a], camera[b]
        if point_a[2] <= 0.06 and point_b[2] <= 0.06:
            continue
        # Clip the edge against the near plane before projecting it.
        if point_a[2] <= 0.06:
            point_a = point_a + (point_b - point_a) * ((0.06 - point_a[2]) / (point_b[2] - point_a[2]))
        if point_b[2] <= 0.06:
            point_b = point_b + (point_a - point_b) * ((0.06 - point_b[2]) / (point_a[2] - point_b[2]))
        line = [(tracker.focals * p[:2] / p[2] + tracker.principal).clip(-2000, 2000)
                for p in (point_a, point_b)]
        draw.line([tuple(p) for p in line], fill=(120, 255, 221, 255), width=2)
    return image


def slam_capture(stereo_config, imu_config, calibration, stop, begin, pixels, state, *, fitted=()):
    import numpy as np
    from PIL import Image

    from .stereo_geometry import calibrated_stereo

    imu = AttitudeSamples(imu_config, stop)
    imu.thread.start()
    quiet_since = None
    reference_attitude = None
    recent_view = None
    seed = None
    startup_deadline = time.monotonic() + 15
    try:
        with Stereo(stereo_config, native_luma=bool(fitted)) as stereo:
            rectifier = None
            if fitted:
                try:
                    rectifier = calibrated_stereo(fitted, stereo, FRAME_SIZE)
                except RuntimeError as error:
                    logging.warning("Local SLAM using approximate geometry: %s", error)
            tracking = StereoMap(calibration, np, rectifier.geometry if rectifier else None)
            if not stereo.start(stop):
                return
            while not stop.is_set():
                start = time.monotonic()
                pair = stereo.read(stop, luma=True)
                if pair is None:
                    break
                timestamp = sum(pair.sensor_times) // 2
                attitude = imu.at(timestamp, np)
                left, right = pair.luma
                if rectifier is not None:
                    left, right = rectifier.rectify(pair.luma)
                    if attitude is not None:
                        attitude = attitude @ rectifier.left_rotation.T
                elif fitted:
                    left, right = (np.asarray(Image.fromarray(plane).resize(FRAME_SIZE, Image.Resampling.BILINEAR))
                                   for plane in pair.luma)
                image = None
                if tracking.origin is None:
                    if attitude is None:
                        phase, count = INITIALIZING, 0
                        if start >= startup_deadline:
                            raise RuntimeError("No recent timestamped IMU orientation")
                    else:
                        phase, count = HOLD_STILL, 0
                        view = left[::8, ::8].astype(np.int16)
                        if (reference_attitude is None or np.trace(attitude.T @ reference_attitude) < 2.997
                                or np.mean(np.abs(view - recent_view)) > 6):
                            quiet_since = timestamp
                            reference_attitude, recent_view = attitude, view
                            seed = None
                        if timestamp - quiet_since >= STILL_NS:
                            if seed is None:
                                seed = tracking.landmarks(tracking.detector.extract(left), right)
                            if seed is not None:
                                phase, count = READY, len(seed.points)
                    if phase == READY and begin.is_set():
                        tracking.set_origin(seed, attitude)
                        image = draw_cube(left, tracking)
                        phase = TRACKING
                    elif phase != READY:
                        begin.clear()
                else:
                    count = tracking.track(tracking.detector.extract(left), right, attitude)
                    phase = TRACKING if count else LOST
                    if count:
                        image = draw_cube(left, tracking)
                if phase in (TRACKING, LOST) and image is None:
                    image = Image.fromarray(left).convert("RGB")
                with pixels.get_lock():
                    if image is not None:
                        shared = memoryview(pixels.get_obj()).cast("B")
                        shared[:LEFT_FRAME_BYTES] = image.tobytes()
                        shared[LEFT_FRAME_BYTES:] = right.tobytes()
                    state[0] = phase
                    state[1] = count
                    state[2] = int(rectifier is not None)
                    if image is not None:
                        state[3] += 1
                stop.wait(max(0, 1 / min(SLAM_FPS, stereo_config.fps) - (time.monotonic() - start)))
    finally:
        stop.set()
        imu.thread.join(3)
        if imu.thread.is_alive():
            raise RuntimeError("SLAM IMU did not release its I2C device")


def capture_slam_preview(stereo, imu, calibration, fitted, begin, stop, pixels, state):
    slam_capture(stereo, imu, calibration, stop, begin, pixels, state, fitted=fitted)


class LocalSlam(LivePreview):
    """Local SLAM controls and status backed by an isolated stereo process."""

    def __init__(self, context, calibration, get_fits=lambda: ()):
        super().__init__(context, "Local SLAM")
        self.calibration = calibration
        self.get_fits = get_fits
        self.phase = INITIALIZING
        self.count = 0
        self.calibrated = False

    def choices(self):
        if not self.active:
            return ("Start", "Back")
        if self.stop_deadline is not None:
            return ()
        if self.phase == READY:
            return ("Begin SLAM", "Cancel")
        if self.phase in (TRACKING, LOST):
            return ("Stop", "Layout")
        return ("Cancel",)

    def start(self, configs):
        self.begin_event = self.context.Event()
        self.launch(capture_slam_preview,
                    (configs["stereo"], configs["imu"], self.calibration, self.get_fits(), self.begin_event),
                    FRAME_BYTES, (INITIALIZING, 0, 0))
        self.phase = INITIALIZING
        self.count = 0
        self.calibrated = False

    def input(self, action, get_configs, can_start, layout, toggle_layout):
        options = self.choices()
        if "Layout" in options:
            self.selected = layout.move(self.selected, action, len(options))
        elif action in ("up", "down") and options:
            self.selected = max(0, min(len(options) - 1, self.selected + (-1 if action == "up" else 1)))
        if action != "press" or not options:
            return False
        label = options[self.selected]
        if label == "Back":
            return True
        if label == "Start":
            if can_start:
                self.start(get_configs())
            else:
                self.message = "Waiting for capture to stop"
        elif label == "Begin SLAM":
            if not self.begin_event.is_set():
                self.begin_event.set()
        elif label == "Layout":
            toggle_layout()
        else:
            self.stop()
        return False

    def poll(self):
        state = self.latest()
        if state is not None:
            phase, self.count, self.calibrated = state
            if phase != self.phase:
                self.selected = 0
            self.phase = phase
        self.finish_if_exited()

    def draw(self, screen, layout):
        from PIL import Image

        if self.active and self.stop_deadline is None and self.phase in (TRACKING, LOST):
            state = f"Tracking  |  {self.count} landmarks" if self.phase == TRACKING else "Tracking lost  |  Return to last view"
            frames = (None, None)
            if self.frame:
                frames = (Image.frombytes("RGB", FRAME_SIZE, self.frame[:LEFT_FRAME_BYTES]),
                          Image.frombytes("L", FRAME_SIZE, self.frame[LEFT_FRAME_BYTES:]))
            screen.slam_preview(frames, state, self.choices(), self.selected, layout, calibrated=self.calibrated)
            return
        if self.stop_deadline is not None:
            status = "Stopping SLAM..."
        elif self.active and self.phase == READY:
            status = "Calibrated stereo ready" if self.calibrated else "Ready with approximate stereo geometry"
        elif self.active and self.phase == HOLD_STILL:
            status = "Hold still. Aim at a well-lit, textured scene."
        elif self.active:
            status = "Starting cameras and IMU. Hold still..."
        else:
            status = self.message
        screen.menu("Local SLAM", self.choices(), self.selected, status)

