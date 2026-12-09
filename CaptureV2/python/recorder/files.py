import csv
import json
import os
import struct
from tempfile import NamedTemporaryFile

IMU_COLUMNS = ("timestamp_ns", "w", "x", "y", "z")
RAW_IMU_FILE = "acceleration.csv"
STEREO_TIMES = struct.Struct("<QQQ")


def sync_file(handle):
    handle.flush()
    os.fsync(handle.fileno())


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        sync_file(handle)


def replace_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        try:
            json.dump(value, handle)
            sync_file(handle)
            os.replace(handle.name, path)
        finally:
            if os.path.exists(handle.name):
                os.unlink(handle.name)


class StereoWriter:
    def __init__(self, handle, raw_config, offset):
        self.handle = handle
        self.raw_config = raw_config
        self.offset = offset
        self.signature = None

    def write(self, pair):
        left, right = pair.frames
        signature = (left.shape, str(left.dtype), left.nbytes)
        if signature != (right.shape, str(right.dtype), right.nbytes):
            raise RuntimeError("Left and right raw layouts differ")
        if self.signature is None:
            header = json.dumps({
                "format": "stereo_raw_v1", "shape": left.shape,
                "dtype": str(left.dtype), "frame_bytes": left.nbytes,
                "pixel_format": str(self.raw_config["format"]),
                "sensor_size": self.raw_config["size"],
                "stride_bytes": self.raw_config["stride"],
                "timestamps": ["trigger_issue", "left_sensor_frame_start", "right_sensor_frame_start"],
                "time_unit": "unix_ns",
            }).encode()
            self.handle.write(struct.pack("<Q", len(header)))
            self.handle.write(header)
            self.signature = signature
        if signature != self.signature:
            raise RuntimeError("Raw layout changed mid-recording")
        self.handle.write(STEREO_TIMES.pack(*(self.offset + t for t in
                                            (pair.trigger, *pair.sensor_times))))
        for frame in pair.frames:
            self.handle.write(memoryview(frame).cast("B"))


def imu_writer(handle):
    writer = csv.writer(handle)
    writer.writerow(IMU_COLUMNS)
    return writer
