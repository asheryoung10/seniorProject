"""Preview and play completed recordings using fixed-size stereo frame offsets."""
from bisect import bisect_right
import csv
from dataclasses import dataclass
import errno
import logging
from math import hypot, isfinite
import stat

from PIL import Image

from .config import THUMBNAIL
from .files import RAW_IMU_FILE, STEREO_TIMES, sync_directory
from .stereo_recording import mono_image, read_pair, stereo_index

FILES = ("stereo.bin", "quaternion.csv", "session.json")
IMU_FILES = (FILES[1], RAW_IMU_FILE)
MIN_FRAME_STEP = 1
MAX_FRAME_STEP = 10
MIN_PLAYBACK_INTERVAL = 1 / 20
MAX_IMU_AGE_NS = 150_000_000
IMU_SEEK_INTERVAL_NS = 2_000_000_000


def recording_files(folder):
    """A manifest is present for recorder sessions made by the current app."""
    names = []
    for name in (FILES[0], *IMU_FILES, FILES[2]):
        try:
            info = (folder / name).lstat()
        except FileNotFoundError:
            if name == FILES[0]:
                raise
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{name} is not a regular recording file")
        names.append(name)
    if not any(name in names for name in IMU_FILES):
        raise FileNotFoundError("Recording is missing its IMU data")
    return tuple(names)


def completed_recordings(root):
    if not root.is_dir():
        return []
    records = []
    for path in root.iterdir():
        if path.name.startswith("."):
            continue
        try:
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                recording_files(path)
                records.append((info.st_mtime_ns, path.name, path))
        except (OSError, ValueError):
            continue
    return [path for _, _, path in sorted(records, reverse=True)]


@dataclass(frozen=True)
class RecordingPreview:
    pairs: int | None
    size_bytes: int
    images: tuple[Image.Image, ...] = ()
    message: str = ""


def _thumbnail(raw, layout):
    image = Image.fromarray(mono_image(raw, layout))
    image.thumbnail(THUMBNAIL, Image.Resampling.BILINEAR)
    return image


def _left_thumbnail(handle, offset, layout):
    handle.seek(offset + STEREO_TIMES.size)
    return _thumbnail(handle.read(layout[1] * layout[2]), layout)


def load_cover(folder):
    """Read the first left frame without decoding the recording."""
    with (folder / "stereo.bin").open("rb") as handle:
        index = stereo_index(handle)
        if index.pairs and index.layout is not None:
            return _left_thumbnail(handle, index.offset, index.layout)
    return None


def load_preview(folder):
    size = sum((folder / name).stat().st_size for name in recording_files(folder))
    with (folder / "stereo.bin").open("rb") as handle:
        try:
            index = stereo_index(handle)
        except ValueError:
            return RecordingPreview(None, size, message="Stereo header could not be read")
        if not index.pairs:
            return RecordingPreview(0, size, message="No complete stereo pairs")
        if index.layout is None:
            return RecordingPreview(index.pairs, size, message="Thumbnail format unavailable")
        try:
            first = _left_thumbnail(handle, index.offset, index.layout)
            last_offset = index.pair_offset(index.pairs - 1)
            last = first if index.pairs == 1 else _left_thumbnail(handle, last_offset, index.layout)
        except ValueError as error:
            return RecordingPreview(index.pairs, size, message=str(error))
        status = "Preview ends at the last complete pair" if index.trailing_bytes else ""
        return RecordingPreview(index.pairs, size, (first, last), status)


class ImuPlayback:
    """Stream the two timestamped samples that bracket the displayed stereo pair."""

    def __init__(self, path):
        self.handle = path.open(newline="", encoding="utf-8")
        self.last_timestamp = None
        self.checkpoints = []
        try:
            self.rewind()
        except BaseException:
            self.handle.close()
            raise

    def rewind(self, timestamp=None):
        if timestamp is not None:
            index = bisect_right(self.checkpoints, timestamp, key=lambda checkpoint: checkpoint[0]) - 1
            if index >= 0:
                stamp, quaternion, offset = self.checkpoints[index]
                self.handle.seek(offset)
                self.rows = csv.DictReader(iter(self.handle.readline, ""), fieldnames=self.fieldnames)
                self.before = (stamp, quaternion)
                self.after = self.read_sample(after_timestamp=stamp)
                return
        self.handle.seek(0)
        self.rows = csv.DictReader(iter(self.handle.readline, ""))
        self.fieldnames = self.rows.fieldnames
        self.before = None
        self.after = self.read_sample()

    def read_sample(self, after_timestamp=None):
        for row in self.rows:
            try:
                timestamp = int(row["timestamp_ns"])
                quaternion = tuple(float(row[axis]) for axis in ("w", "x", "y", "z"))
            except (KeyError, TypeError, ValueError):
                continue
            norm = hypot(*quaternion)
            if timestamp > 0 and (after_timestamp is None or timestamp > after_timestamp) and isfinite(norm) and norm:
                quaternion = tuple(value / norm for value in quaternion)
                if not self.checkpoints or timestamp - self.checkpoints[-1][0] >= IMU_SEEK_INTERVAL_NS:
                    # Keep a sparse bookmark so reverse stepping stays local.
                    self.checkpoints.append((timestamp, quaternion, self.handle.tell()))
                return timestamp, quaternion
        return None

    def at(self, timestamp):
        if timestamp <= 0:
            return None
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self.rewind(timestamp)
        self.last_timestamp = timestamp
        while self.after is not None and self.after[0] <= timestamp:
            self.before = self.after
            self.after = self.read_sample(after_timestamp=self.before[0])
        previous = self.before
        following = self.after
        if previous is not None and timestamp - previous[0] > MAX_IMU_AGE_NS:
            previous = None
        if following is not None and following[0] - timestamp > MAX_IMU_AGE_NS:
            following = None
        if previous is None or following is None:
            nearest = previous or following
            return nearest[1] if nearest is not None else None
        fraction = (timestamp - previous[0]) / (following[0] - previous[0])
        left, right = previous[1], following[1]
        if sum(a * b for a, b in zip(left, right)) < 0:
            right = tuple(-value for value in right)
        blend = tuple(a + (b - a) * fraction for a, b in zip(left, right))
        norm = hypot(*blend)
        return tuple(value / norm for value in blend)

    def close(self):
        self.handle.close()


@dataclass(frozen=True)
class PlaybackFrame:
    index: int
    images: tuple[Image.Image, Image.Image]
    quaternion: tuple[float, float, float, float] | None = None


class StereoPlayback:
    """Read only the displayed stereo pairs and hold the file while the page is open."""

    def __init__(self, folder):
        self.handle = (folder / "stereo.bin").open("rb")
        try:
            self.index = stereo_index(self.handle)
            if self.index.layout is None or not self.index.pairs:
                raise ValueError("No playable stereo pairs")
            self.interval = self._frame_interval()
        except BaseException:
            self.handle.close()
            raise
        self.imu = None
        try:
            imu_file = next(name for name in recording_files(folder) if name in IMU_FILES)
            self.imu = ImuPlayback(folder / imu_file)
        except (OSError, ValueError, csv.Error) as error:
            logging.warning("Opening recorded IMU: %s", error)
        self.current = None
        self.next_due = 0.0

    def _frame_interval(self):
        if self.index.pairs == 1:
            return MIN_PLAYBACK_INTERVAL
        times = []
        for index in (0, self.index.pairs - 1):
            self.handle.seek(self.index.pair_offset(index))
            raw = self.handle.read(STEREO_TIMES.size)
            if len(raw) != STEREO_TIMES.size:
                return MIN_PLAYBACK_INTERVAL
            trigger, _, _ = STEREO_TIMES.unpack(raw)
            times.append(trigger)
        interval = (times[1] - times[0]) / (1e9 * (self.index.pairs - 1))
        return max(MIN_PLAYBACK_INTERVAL, interval)

    def advance(self, now, step):
        if self.current is not None and now < self.next_due:
            return self.current
        last = self.index.pairs - 1
        if self.current is None or self.current.index == last:
            index = 0
        else:
            step = min(MAX_FRAME_STEP, max(MIN_FRAME_STEP, step))
            index = min(last, self.current.index + step)
        self.next_due = now + self.interval
        return self.frame_at(index)

    def frame_at(self, index):
        index = min(self.index.pairs - 1, max(0, index))
        if self.current is not None and self.current.index == index:
            return self.current
        times, images = read_pair(self.handle, self.index, index)
        left, right = (_thumbnail(image, self.index.layout) for image in images)
        trigger, left_ns, right_ns = times
        timestamp = (left_ns + right_ns) // 2 if left_ns and right_ns else trigger
        quaternion = self.orientation_at(timestamp)
        self.current = PlaybackFrame(index, (left, right), quaternion)
        return self.current

    def orientation_at(self, timestamp):
        if self.imu is not None:
            try:
                return self.imu.at(timestamp)
            except (OSError, ValueError, csv.Error) as error:
                logging.warning("Reading recorded IMU: %s", error)
                self.imu.close()
                self.imu = None
        return None

    def close(self):
        self.handle.close()
        if self.imu is not None:
            self.imu.close()


def delete_recording(root, folder):
    if (folder.parent != root or not folder.name or folder.name.startswith(".")
            or not stat.S_ISDIR(folder.lstat().st_mode)):
        raise ValueError("Recording is outside the recordings list")
    files = recording_files(folder)
    # Delete only recording artifacts; a user may have placed other files here.
    for name in reversed(files):
        (folder / name).unlink()
    try:
        folder.rmdir()
    except OSError as error:
        if error.errno != errno.ENOTEMPTY:
            raise
    sync_directory(root)
