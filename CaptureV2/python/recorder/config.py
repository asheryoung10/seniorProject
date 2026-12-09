from dataclasses import dataclass
from pathlib import Path
import argparse

from .exposure import MAX_EXPOSURE_US, MIN_EXPOSURE_US
from .imu_calibration import ImuCalibration

PROJECT = Path(__file__).resolve().parents[1]
DESKTOP = PROJECT.parent.parent
DEFAULT_TRIGGER = DESKTOP / "seniorProject/Capture/ov9281_libcamera/ov9281_trigger"
PREVIEW_STREAM_SIZE = (320, 200)
THUMBNAIL = (144, 90)
THUMB_BYTES = THUMBNAIL[0] * THUMBNAIL[1]
STEREO_BASELINE_M = 0.1016


@dataclass(frozen=True)
class StereoConfig:
    trigger_bin: Path
    camera_indices: tuple[int, int]
    camera_buses: tuple[int, int]
    gpiochip: int
    line: int
    fps: float
    max_skew_ms: float
    exposure_us: int
    gain: float
    auto_exposure: bool = False
    single_shot: bool = False


@dataclass(frozen=True)
class ImuConfig:
    bus: int
    address: int
    divider: int
    calibration: ImuCalibration | None = None


def stereo_args(parser):
    parser.add_argument("--trigger-bin", type=Path, default=DEFAULT_TRIGGER)
    parser.add_argument("--left", type=int, default=0)
    parser.add_argument("--right", type=int, default=1)
    parser.add_argument("--camera-buses", type=int, nargs=2, default=(10, 11))
    parser.add_argument("--gpiochip", type=int, default=0)
    parser.add_argument("--trigger-line", type=int, default=23)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--max-skew-ms", type=float, default=2)
    parser.add_argument("--exposure-us", type=int, default=2500)
    parser.add_argument("--gain", type=float, default=4)


def imu_args(parser):
    parser.add_argument("--imu-bus", type=int, default=1)
    parser.add_argument("--imu-address", type=lambda value: int(value, 0), default=0x68)
    parser.add_argument("--dmp-divider", type=int, choices=range(256), default=4,
                        metavar="0..255")


def stereo_config(args):
    if args.left == args.right or len(set(args.camera_buses)) != 2:
        raise argparse.ArgumentTypeError("Select two different camera indices and buses")
    if not 0 < args.fps <= 300 or not 0 < args.max_skew_ms <= 100:
        raise argparse.ArgumentTypeError("FPS must be in (0, 300] and skew in (0, 100] ms")
    if not MIN_EXPOSURE_US <= args.exposure_us <= MAX_EXPOSURE_US or not 1 <= args.gain <= 16:
        raise argparse.ArgumentTypeError("Exposure must be 1..3000 us and gain must be 1..16")
    return StereoConfig(args.trigger_bin.expanduser().resolve(), (args.left, args.right),
                        tuple(args.camera_buses), args.gpiochip, args.trigger_line,
                        args.fps, args.max_skew_ms, args.exposure_us, args.gain)


def imu_config(args):
    return ImuConfig(args.imu_bus, args.imu_address, args.dmp_divider)
