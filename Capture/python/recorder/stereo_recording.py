"""Read the recorder's fixed-length stereo_raw_v1 image pairs."""
from dataclasses import dataclass
import json
import os
import struct

from .files import STEREO_TIMES

HEADER_LENGTH = struct.Struct("<Q")
MAX_HEADER_BYTES = 65536


def read_stereo_header(handle):
    raw_length = handle.read(HEADER_LENGTH.size)
    if len(raw_length) != HEADER_LENGTH.size:
        raise ValueError("Missing stereo header")
    length, = HEADER_LENGTH.unpack(raw_length)
    if not 0 < length <= MAX_HEADER_BYTES:
        raise ValueError("Invalid stereo header length")
    raw_header = handle.read(length)
    if len(raw_header) != length:
        raise ValueError("Incomplete stereo header")
    header = json.loads(raw_header)
    if not isinstance(header, dict) or header.get("format") != "stereo_raw_v1":
        raise ValueError("Unknown stereo recording format")
    frame_bytes = header.get("frame_bytes")
    if type(frame_bytes) is not int or frame_bytes < 1:
        raise ValueError("Invalid stereo frame size")
    return header


def _mono_layout(header):
    pixel_format = header.get("pixel_format")
    if pixel_format is None and header.get("dtype") == "uint8" and header.get("shape") == [400, 1280]:
        # The original rig stored 640x400 monochrome data in 16-bit rows.
        return 640, 400, 1280, 2
    if pixel_format not in ("R8", "R16"):
        return None
    size, stride = header.get("sensor_size"), header.get("stride_bytes")
    if (not isinstance(size, list) or len(size) != 2 or type(stride) is not int
            or not all(type(value) is int and 0 < value <= 4096 for value in size)):
        return None
    width, height = size
    pixel_bytes = 2 if pixel_format == "R16" else 1
    if not width * pixel_bytes <= stride <= 16384 or height * stride != header["frame_bytes"]:
        return None
    return width, height, stride, pixel_bytes


@dataclass(frozen=True)
class StereoIndex:
    offset: int
    pair_bytes: int
    pairs: int
    trailing_bytes: int
    layout: tuple[int, int, int, int] | None

    def pair_offset(self, index):
        return self.offset + index * self.pair_bytes


def stereo_index(handle):
    header = read_stereo_header(handle)
    offset = handle.tell()
    pair_bytes = STEREO_TIMES.size + 2 * header["frame_bytes"]
    count, trailing = divmod(os.fstat(handle.fileno()).st_size - offset, pair_bytes)
    return StereoIndex(offset, pair_bytes, max(0, count), trailing, _mono_layout(header))


def mono_image(raw, layout, *, native=False):
    import numpy as np

    width, height, stride, pixel_bytes = layout
    if len(raw) != stride * height:
        raise ValueError("Incomplete stereo image")
    if native and pixel_bytes == 2:
        return np.ndarray((height, width), dtype="<u2", buffer=raw, strides=(stride, 2))
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
    # On the rig R16 stores little-endian pixels and the upper bytes give luma.
    return rows[:, pixel_bytes - 1:width * pixel_bytes:pixel_bytes]


def read_pair(handle, index, frame):
    handle.seek(index.pair_offset(frame))
    raw = memoryview(handle.read(index.pair_bytes))
    if len(raw) != index.pair_bytes:
        raise ValueError("Incomplete stereo pair")
    timestamp_bytes = STEREO_TIMES.size
    split = timestamp_bytes + (index.pair_bytes - timestamp_bytes) // 2
    return STEREO_TIMES.unpack_from(raw), (raw[timestamp_bytes:split], raw[split:])


@dataclass(frozen=True)
class RecordedPair:
    trigger_ns: int
    left_sensor_ns: int
    right_sensor_ns: int
    left: object
    right: object

    @property
    def timestamp_ns(self):
        if self.left_sensor_ns and self.right_sensor_ns:
            return (self.left_sensor_ns + self.right_sensor_ns) // 2
        return self.trigger_ns


def iter_stereo_pairs(path, *, native=False):
    """Yield complete pairs as full-size monochrome arrays in left/right order."""
    with open(path, "rb") as handle:
        index = stereo_index(handle)
        if index.layout is None:
            raise ValueError("Unsupported raw stereo layout")
        for frame in range(index.pairs):
            times, images = read_pair(handle, index, frame)
            yield RecordedPair(*times, *(mono_image(image, index.layout, native=native) for image in images))
