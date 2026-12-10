import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from threading import Event
import time

from recorder.config import stereo_args, stereo_config
from recorder.files import StereoWriter, sync_file
from recorder.stereo import Stereo
from recorder.timing import epoch_anchor, epoch_offset


def main():
    parser = argparse.ArgumentParser(description="Prove one hardware pulse returns a timestamped stereo pair")
    stereo_args(parser)
    parser.add_argument("--pairs", type=int, default=120)
    parser.add_argument("--output", type=Path, help="Optional new stereo.bin")
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("Use at least two pairs")
    try:
        config = stereo_config(args)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    anchor = epoch_anchor()
    stop = Event()
    trigger_times, left_delay, right_delay, skew = [], [], [], []
    with ExitStack() as stack:
        stereo = stack.enter_context(Stereo(config))
        stereo.start(stop)
        writer = None
        if args.output:
            handle = stack.enter_context(args.output.open("xb", buffering=1024**2))
            writer = StereoWriter(handle, stereo.raw_config, epoch_offset(anchor))
        next_pulse = time.monotonic()
        for index in range(args.pairs):
            pair = stereo.read(stop, raw=writer is not None)
            left, right = pair.sensor_times
            trigger_times.append(pair.trigger)
            left_delay.append((left - pair.trigger) / 1e6)
            right_delay.append((right - pair.trigger) / 1e6)
            skew.append(abs(left - right) / 1e6)
            if writer:
                writer.write(pair)
            if (index + 1) % 30 == 0:
                stereo.check_quiet(stop)
                next_pulse = time.monotonic()
            else:
                next_pulse += 1 / config.fps
                now = time.monotonic()
                time.sleep(max(0, next_pulse - now))
                next_pulse = max(next_pulse, now)
        stereo.check_quiet(stop)
        if writer:
            sync_file(handle)
    elapsed = (trigger_times[-1] - trigger_times[0]) / 1e9
    print(f"{len(skew)} accepted pairs at {(len(skew)-1)/elapsed:.1f} pairs/s including quiet checks")
    print(f"Frame-start skew median {median(skew):.3f} ms, max {max(skew):.3f} ms")
    print(f"GPIO issue to frame start medians {median(left_delay):.3f} ms left, {median(right_delay):.3f} ms right")
    print("Startup and between-pulse quiet checks passed")


if __name__ == "__main__":
    main()
