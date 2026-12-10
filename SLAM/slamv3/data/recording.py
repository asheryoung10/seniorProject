"""Stereo recordings: find them on disk and load one into memory (or memmap for very large captures).

Layouts understood (checked in this order):

  stereo.bin, stereo_raw_v1   Header has `shape`, `pixel_format` (R16 or R8; legacy omits pixel_format with [400, 1280]).
                              Each record: 3 x uint64 timestamps (trigger, left sensor, right sensor) + left + right buffers.
  stereo_export/              left/N.png, right/N.png, timestamps.csv ("t_ns,left/N.png,right/N.png" per line).

Optional side files: quaternion.csv (IMU orientation: timestamp_ns,w,x,y,z), session.json (recorder settings).
Nothing is ever written into a recording except SLAM results under <recording>/slamOutput/.
"""
from __future__ import annotations

import csv
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

OUTPUT_FOLDER = 'slamOutput'
MEMMAP_THRESHOLD_BYTES = 1_500_000_000
Progress = Callable[[float, str], None]


class Cancelled(Exception):
    """Raised inside long operations when the caller's cancel flag is set."""


def _raw_header(path: Path) -> tuple[dict, int]:
    with open(path, 'rb') as stream:
        n = struct.unpack('<Q', stream.read(8))[0]
        return json.loads(stream.read(n)), 8 + n


def _raw_dtype(header: dict) -> np.dtype:
    h, w = header['shape']
    return np.dtype([('t', '<u8', 3), ('a', 'u1', (h, w)), ('b', 'u1', (h, w))])


def _raw_geometry(header: dict) -> tuple[int, int, int, int]:
    """Return (width_px, height_px, stride_bytes, pixel_bytes)."""
    h, stride = (int(v) for v in header['shape'])
    fmt = header.get('pixel_format')
    if fmt == 'R8':
        size = header.get('sensor_size') or [stride, h]
        return int(size[0]), int(size[1]), int(header.get('stride_bytes', stride)), 1
    # R16 or legacy [400, 1280]
    size = header.get('sensor_size') or [stride // 2, h]
    return int(size[0]), int(size[1]), int(header.get('stride_bytes', stride)), 2


def _extract_times(t_arr: np.ndarray) -> np.ndarray:
    """Use sensor midpoint when both sensor stamps are non-zero, otherwise trigger time."""
    t_trig = np.asarray(t_arr[:, 0], np.int64)
    t_l = np.asarray(t_arr[:, 1], np.int64)
    t_r = np.asarray(t_arr[:, 2], np.int64)
    has_sensor = (t_l > 0) & (t_r > 0)
    return np.where(has_sensor, (t_l + t_r) // 2, t_trig)


def _export_rows(folder: Path) -> list[tuple[int, Path, Path]]:
    rows = []
    with open(folder / 'stereo_export' / 'timestamps.csv', newline='') as stream:
        for row in csv.reader(stream):
            if len(row) == 3:
                rows.append((int(row[0]), folder / 'stereo_export' / row[1], folder / 'stereo_export' / row[2]))
    return rows


@dataclass
class RecordingSource:
    """A recording found on disk, described without loading its images."""
    path: Path
    layout: str            # 'raw_new', 'export', 'raw_old'
    pairs: int
    duration_s: float
    has_imu: bool
    image_size: tuple[int, int] = (640, 400)
    camera_indices: tuple[int, int] | None = None

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def output_dir(self) -> Path:
        return self.path / OUTPUT_FOLDER

    @property
    def size_bytes(self) -> int:
        """Approximate memory needed once unpacked."""
        w, h = self.image_size
        return self.pairs * 2 * w * h

    def runs(self) -> list[Path]:
        """SLAM runs saved in this recording, newest first."""
        if not self.output_dir.is_dir():
            return []
        return sorted((d for d in self.output_dir.iterdir() if (d / 'run.json').is_file()), reverse=True)


def _read_camera_indices(folder: Path) -> tuple[int, int] | None:
    session_file = folder / 'session.json'
    if not session_file.is_file():
        return None
    try:
        sess = json.loads(session_file.read_text())
        idx = sess.get('configuration', {}).get('stereo', {}).get('camera_indices')
        if isinstance(idx, list) and len(idx) == 2:
            return int(idx[0]), int(idx[1])
    except (OSError, ValueError, TypeError):
        pass
    return None


def describe(folder: Path) -> RecordingSource | None:
    """RecordingSource for a folder, or None if it holds no recording. Reads headers only."""
    folder = Path(folder)
    has_imu = (folder / 'quaternion.csv').is_file()
    bin_file, export = folder / 'stereo.bin', folder / 'stereo_export' / 'timestamps.csv'
    try:
        if bin_file.is_file():
            header, offset = _raw_header(bin_file)
            if 'timestamps' in header or not export.is_file():
                if header.get('format') != 'stereo_raw_v1':
                    return None
                dtype = _raw_dtype(header)
                w, h, *_ = _raw_geometry(header)
                count = (bin_file.stat().st_size - offset) // dtype.itemsize
                if count >= 2:
                    mm = np.memmap(bin_file, dtype=dtype, mode='r', offset=offset, shape=(count,))
                    ends = _extract_times(mm['t'][[0, -1]])
                    dur = float(ends[-1] - ends[0]) / 1e9
                    del mm
                else:
                    dur = 0.0
                return RecordingSource(folder, 'raw_new' if 'timestamps' in header else 'raw_old', int(count),
                                       dur, has_imu, (w, h), _read_camera_indices(folder))
        if export.is_file():
            rows = _export_rows(folder)
            return RecordingSource(folder, 'export', len(rows), (rows[-1][0] - rows[0][0]) / 1e9 if len(rows) > 1 else 0.0,
                                   has_imu, camera_indices=_read_camera_indices(folder))
    except (OSError, ValueError, KeyError, struct.error):
        return None
    return None


def discover(root: Path, depth: int = 2) -> list[RecordingSource]:
    """Recordings in `root` and up to `depth` folder levels below it. A recording's own subfolders are not searched
    (the root always is, even when it is a recording itself)."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    found, stack = [], [(root, 0)]
    while stack:
        folder, level = stack.pop()
        source = describe(folder)
        if source is not None:
            found.append(source)
            if level > 0:
                continue
        if level < depth:
            try:
                children = sorted(p for p in folder.iterdir()
                                  if p.is_dir() and not p.name.startswith('.') and p.name not in (OUTPUT_FOLDER, 'stereo_export'))
            except OSError:
                children = []
            stack.extend((c, level + 1) for c in reversed(children))
    return found


@dataclass
class ImuData:
    times_ns: np.ndarray          # (M,) int64
    quaternions: np.ndarray       # (M, 4) w, x, y, z

    def euler_deg(self) -> np.ndarray:
        """Roll, pitch, yaw in degrees (for plotting)."""
        w, x, y, z = self.quaternions.T
        roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
        yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        return np.c_[roll, pitch, yaw]


def load_imu(folder: Path) -> ImuData | None:
    path = Path(folder) / 'quaternion.csv'
    if not path.is_file():
        return None
    data = np.genfromtxt(path, delimiter=',', names=True)
    if data.size == 0:
        return None
    data = np.atleast_1d(data)
    return ImuData(data['timestamp_ns'].astype(np.int64), np.c_[data['w'], data['x'], data['y'], data['z']])


@dataclass
class StereoRecording:
    """A recording held in memory (or memmapped): left/right images in calibration order (left = reference camera)."""
    source: RecordingSource
    left: np.ndarray               # (N, H, W) uint8
    right: np.ndarray              # (N, H, W) uint8
    times_ns: np.ndarray           # (N,) int64, one time per stereo pair
    imu: ImuData | None = None
    session: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return self.source.path

    @property
    def name(self) -> str:
        return self.source.name

    @property
    def output_dir(self) -> Path:
        return self.source.output_dir

    @property
    def image_size(self) -> tuple[int, int]:
        """(width, height)."""
        return int(self.left.shape[2]), int(self.left.shape[1])

    @property
    def camera_indices(self) -> tuple[int, int] | None:
        return self.source.camera_indices

    def __len__(self) -> int:
        return len(self.times_ns)

    def pair(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return np.ascontiguousarray(self.left[i]), np.ascontiguousarray(self.right[i])

    def times_s(self) -> np.ndarray:
        return (self.times_ns - self.times_ns[0]) / 1e9

    @property
    def duration_s(self) -> float:
        return float(self.times_s()[-1]) if len(self) > 1 else 0.0

    @property
    def fps(self) -> float:
        return (len(self) - 1) / self.duration_s if self.duration_s > 0 else 0.0

    def dropped_frames(self) -> np.ndarray:
        """Indices i where the gap from pair i-1 to i is more than 1.5 x the median interval."""
        if len(self) < 3:
            return np.empty(0, int)
        dt = np.diff(self.times_ns)
        return np.flatnonzero(dt > 1.5 * np.median(dt)) + 1

    def info(self) -> dict:
        out = dict(name=self.name, layout=self.source.layout, pairs=len(self), duration_s=round(self.duration_s, 2),
                   fps=round(self.fps, 2), image_size=self.image_size, imu_samples=0 if self.imu is None else len(self.imu.times_ns),
                   dropped_frames=int(len(self.dropped_frames())), memory_mb=round((self.left.nbytes + self.right.nbytes) / 2 ** 20))
        stereo = self.session.get('streams', {}).get('stereo', {})
        if stereo:
            out.update(exposure_us=stereo.get('exposure_us'), gain=stereo.get('analogue_gain'))
        return out


def load(source: RecordingSource | Path, progress: Progress | None = None, cancel: Callable[[], bool] | None = None) -> StereoRecording:
    """Read every stereo pair into memory (or memmap if > 1.5 GB). `progress(fraction, text)` is called as it goes;
    `cancel()` returning True stops with Cancelled."""
    source = source if isinstance(source, RecordingSource) else describe(Path(source))
    if source is None:
        raise ValueError('not a recording folder')
    progress = progress or (lambda f, t: None)
    cancel = cancel or (lambda: False)
    notes = []
    if source.layout in ('raw_new', 'raw_old'):
        left, right, times, memmapped = _load_raw(source.path / 'stereo.bin', progress=progress, cancel=cancel)
        notes.append('stereo.bin (memmapped)' if memmapped else 'stereo.bin')
    else:
        left, right, times, missing = _load_export(source.path, progress, cancel)
        notes.append('stereo_export PNGs')
        if missing:
            notes.append(f'{missing} pairs listed in timestamps.csv have missing PNGs and were skipped')
    session_file = source.path / 'session.json'
    session = json.loads(session_file.read_text()) if session_file.is_file() else {}
    progress(1.0, f'{len(times)} pairs ready')
    return StereoRecording(source, left, right, times, load_imu(source.path), session, notes)


def _load_raw(path: Path, progress: Progress, cancel) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    header, offset = _raw_header(path)
    dtype = _raw_dtype(header)
    count = (path.stat().st_size - offset) // dtype.itemsize
    records = np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=(count,))
    w_px, h_px, _stride, pixel_bytes = _raw_geometry(header)
    start_byte = pixel_bytes - 1
    end_byte = w_px * pixel_bytes
    times = _extract_times(records['t'])

    if count * 2 * h_px * w_px > MEMMAP_THRESHOLD_BYTES:
        left_view = records['a'][:, :h_px, start_byte:end_byte:pixel_bytes]
        right_view = records['b'][:, :h_px, start_byte:end_byte:pixel_bytes]
        progress(1.0, f'memmapped {count} pairs')
        return left_view, right_view, times, True

    a = np.empty((count, h_px, w_px), np.uint8)
    b = np.empty_like(a)
    chunk = 64
    for start in range(0, count, chunk):
        if cancel():
            raise Cancelled()
        block = records[start:start + chunk]
        a[start:start + len(block)] = block['a'][:, :h_px, start_byte:end_byte:pixel_bytes]
        b[start:start + len(block)] = block['b'][:, :h_px, start_byte:end_byte:pixel_bytes]
        progress((start + len(block)) / max(count, 1), f'reading stereo.bin {start + len(block)}/{count}')
    del records
    return a, b, times, False


def _load_export(folder: Path, progress: Progress, cancel) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    rows = [r for r in _export_rows(folder) if r[1].is_file() and r[2].is_file()]
    missing = len(_export_rows(folder)) - len(rows)
    if not rows:
        raise ValueError('stereo_export has no readable pairs')
    first = cv2.imread(str(rows[0][1]), cv2.IMREAD_GRAYSCALE)
    left = np.empty((len(rows), *first.shape), np.uint8)
    right = np.empty_like(left)

    def read(i):
        left[i] = cv2.imread(str(rows[i][1]), cv2.IMREAD_GRAYSCALE)
        right[i] = cv2.imread(str(rows[i][2]), cv2.IMREAD_GRAYSCALE)

    with ThreadPoolExecutor(8) as pool:
        for done, _ in enumerate(pool.map(read, range(len(rows))), 1):
            if cancel():
                pool.shutdown(cancel_futures=True)
                raise Cancelled()
            if done % 50 == 0 or done == len(rows):
                progress(done / len(rows), f'reading PNGs {done}/{len(rows)}')
    return left, right, np.array([r[0] for r in rows], np.int64), missing
