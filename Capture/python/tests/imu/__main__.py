import argparse
from contextlib import ExitStack
from pathlib import Path
from threading import Event

from recorder.config import imu_args, imu_config
from recorder.files import imu_writer, sync_file
from recorder.imu import Imu
from recorder.timing import epoch_anchor, epoch_offset


def main():
    parser = argparse.ArgumentParser(description="Measure timestamped MPU-6050 DMP output")
    imu_args(parser)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--output", type=Path, help="Optional new quaternion.csv")
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("Use at least two samples")
    stop = Event()
    offset = epoch_offset(epoch_anchor())
    prior = None
    with ExitStack() as stack:
        imu = stack.enter_context(Imu(imu_config(args)))
        writer = None
        if args.output:
            handle = stack.enter_context(args.output.open("x", newline="", encoding="utf-8"))
            writer = imu_writer(handle)
        imu.start()
        for index in range(args.samples):
            timestamp, q = imu.read(stop)
            if prior is not None and timestamp <= prior:
                raise RuntimeError("IMU timestamps did not increase")
            if prior is None:
                start = timestamp
            prior = timestamp
            values = [f"{value:.6f}" for value in q]
            if writer:
                writer.writerow((timestamp + offset, *values))
            if index % 20 == 0:
                print(f"{timestamp + offset}  " + "  ".join(values))
        if writer:
            sync_file(handle)
    rate = (args.samples - 1) * 1e9 / (timestamp - start)
    print(f"{args.samples} samples at {rate:.1f} Hz, {imu.overflows} FIFO overflows, "
          f"up to {imu.max_pending} packets queued")
    if imu.overflows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
