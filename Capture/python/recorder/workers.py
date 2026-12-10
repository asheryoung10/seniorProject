from contextlib import ExitStack
from dataclasses import asdict, dataclass
import logging
import signal
import time

from .config import THUMBNAIL
from .exposure import metered_exposure, scene_luma
from .files import StereoWriter, imu_writer, sync_file
from .gpio import gpio_workdir
from .imu import Imu, RawImu
from .imu_calibration import CALIBRATION_SAMPLES, fit_upright
from .imu_pose import InertialPose, conjugate, multiply, normalized
from .stereo import Stereo
from .timing import RateWindow, epoch_offset


def wait_for_gate(channel, gate, stop, stage="ready"):
    channel.send((stage, None))
    while not stop.is_set():
        if gate.wait(0.05):
            return not stop.is_set()
    return False


@dataclass
class StereoCommands:
    exposure: object
    fire: object | None
    preview_size: tuple[int, int] = THUMBNAIL


def stereo_loop(config, folder, anchor, stop, gate, channel, preview_enabled, display, commands, capture_gate=None):
    count = largest_skew = 0
    first_trigger = last_trigger = None
    next_pulse = preview_due = 0.0
    with ExitStack() as resources:
        stereo = resources.enter_context(Stereo(config))
        if not wait_for_gate(channel, gate, stop) or not stereo.start(stop):
            return {"pairs": count}
        initial_controls = last_recorded_controls = stereo.applied
        exposure_changes = []
        channel.send(("exposure", (stereo.requested_exposure, *initial_controls)))
        if config.single_shot:
            channel.send(("started", None))
        writer = None
        adaptive_exposure = config.auto_exposure and not config.single_shot
        if folder:
            handle = resources.enter_context((folder / "stereo.bin").open("xb", buffering=1024**2))
            writer = StereoWriter(handle, stereo.raw_config, epoch_offset(anchor))
        if capture_gate is not None and not wait_for_gate(channel, capture_gate, stop, "armed"):
            return {"pairs": count}
        now = time.monotonic()
        next_meter = now + 1
        rate_window = RateWindow(now)
        preview_size = commands.preview_size if commands is not None else THUMBNAIL
        while not stop.is_set():
            now = time.monotonic()
            previewing = preview_enabled.is_set()
            if previewing:
                rate = rate_window.sample(now, count)
                if rate is not None:
                    channel.send(("rate", rate))
            if config.single_shot:
                if not stereo.check_quiet(stop, seconds=0):
                    break
                if not commands.fire.wait(0.05):
                    continue
                commands.fire.clear()
                if not stereo.check_quiet(stop, seconds=0):
                    break
            elif folder is None and not config.auto_exposure:
                candidate = commands.exposure.value
                if candidate != stereo.requested_exposure:
                    if not stereo.set_exposure(candidate, stop):
                        break
                    channel.send(("exposure", (stereo.requested_exposure, *stereo.applied)))
            show = config.single_shot or (previewing and now >= preview_due)
            meter = adaptive_exposure and now >= next_meter and (writer is not None or show)
            pair = stereo.read(stop, raw=writer is not None, preview=show, luma=meter,
                               preview_size=preview_size)
            if pair is None:
                break
            if writer:
                writer.write(pair)
                if stereo.applied != last_recorded_controls:
                    last_recorded_controls = stereo.applied
                    exposure, gain = last_recorded_controls
                    exposure_changes.append({"pair": count + 1, "exposure_us": exposure, "analogue_gain": gain})
            if show:
                with display.get_lock():
                    display.get_obj()[:] = b"".join(pair.previews)
                preview_due = now + 0.1
            skew = abs(pair.sensor_times[0] - pair.sensor_times[1])
            largest_skew = max(largest_skew, skew)
            count += 1
            if config.single_shot:
                channel.send(("pulse", (count, skew)))
                continue
            if count == 1:
                channel.send(("started", None))
            if writer is not None:
                last_trigger = pair.trigger
                if first_trigger is None:
                    first_trigger = last_trigger
            if meter and not stop.is_set():
                previous = stereo.requested_exposure
                candidate = metered_exposure(previous, *(scene_luma(plane) for plane in pair.luma))
                if abs(candidate - previous) >= max(25, previous * 0.05):
                    if not stereo.set_exposure(candidate, stop):
                        break
                    if writer is None or preview_enabled.is_set():
                        channel.send(("exposure", (stereo.requested_exposure, *stereo.applied)))
                next_meter = time.monotonic() + 1
            fps = config.fps if folder else min(12, config.fps)
            next_pulse = max(now, next_pulse) + 1 / fps
            stop.wait(max(0, next_pulse - time.monotonic()))
        if writer:
            sync_file(handle)
    exposure, gain = initial_controls if writer is not None else stereo.applied or (None, None)
    fps = (count - 1) * 1e9 / (last_trigger - first_trigger) if first_trigger is not None and last_trigger > first_trigger else None
    return {"pairs": count, "max_frame_start_skew_ns": largest_skew,
            "exposure_us": exposure, "analogue_gain": gain, "exposure_changes": exposure_changes, "fps": fps}


def imu_loop(config, folder, anchor, stop, gate, channel, preview_enabled, display, reset, capture_gate=None):
    count = 0
    origin = None
    offset = epoch_offset(anchor)
    with ExitStack() as resources:
        imu = resources.enter_context(Imu(config))
        if not wait_for_gate(channel, gate, stop):
            return {"samples": count}
        writer = None
        if folder:
            handle = resources.enter_context((folder / "quaternion.csv").open(
                "x", newline="", encoding="utf-8", buffering=65536))
            writer = imu_writer(handle)
        if capture_gate is not None and not wait_for_gate(channel, capture_gate, stop, "armed"):
            return {"samples": count}
        imu.start()
        rate_window = RateWindow(time.monotonic())
        while not stop.is_set():
            sample = imu.read(stop)
            if sample is None:
                break
            timestamp, values = sample
            if writer:
                writer.writerow((timestamp + offset, *(f"{value:.6f}" for value in values)))
            if preview_enabled.is_set():
                if reset is not None and reset.is_set():
                    reset.clear()
                    origin = conjugate(normalized(values))
                if origin is not None:
                    values = multiply(origin, normalized(values))
                with display.get_lock():
                    display.get_obj()[:] = values
                rate = rate_window.sample(time.monotonic(), count + 1)
                if rate is not None:
                    channel.send(("rate", rate))
            count += 1
            if count == 1:
                channel.send(("started", None))
        if writer:
            sync_file(handle)
    return {"samples": count, "fifo_overflows": imu.overflows, "max_queued_packets": imu.max_pending}


def raw_imu_loop(config, folder, anchor, stop, gate, channel, preview_enabled, display, reset, capture_gate=None):
    if folder is not None:
        raise ValueError("Raw IMU is a preview tool")
    if config.calibration is None:
        raise RuntimeError("Calibrate the IMU before using raw data")
    count = 0
    with RawImu(config) as imu:
        if not wait_for_gate(channel, gate, stop):
            return {"samples": count}
        pose = InertialPose()
        rate_window = RateWindow(time.monotonic())
        while not stop.is_set():
            sample = imu.read(stop)
            if sample is None:
                break
            timestamp, acceleration, gyro = sample
            acceleration, gyro = config.calibration.correct(acceleration, gyro)
            values = pose.update(timestamp, acceleration, gyro)
            if values is None:
                continue
            if preview_enabled.is_set():
                if reset is not None and reset.is_set():
                    reset.clear()
                    pose.reset()
                    values = pose.pose()
                with display.get_lock():
                    display.get_obj()[:] = values
                rate = rate_window.sample(time.monotonic(), count + 1)
                if rate is not None:
                    channel.send(("rate", rate))
            count += 1
            if count == 1:
                channel.send(("started", None))
    return {"samples": count}


def imu_calibration_loop(config, folder, anchor, stop, gate, channel, preview_enabled, display, reset, capture_gate):
    with RawImu(config) as imu:
        if not wait_for_gate(channel, gate, stop):
            return {}
        channel.send(("started", None))
        deadline = time.monotonic() + 18
        samples = []
        while not stop.is_set():
            sample = imu.read(stop)
            if sample is None:
                break
            _, acceleration, gyro = sample
            samples.append((*acceleration, *gyro))
            if len(samples) == CALIBRATION_SAMPLES:
                calibration, instruction = fit_upright(samples)
                if calibration is not None:
                    return {"calibration": asdict(calibration)}
                channel.send(("calibration_status", instruction))
                samples.clear()
            if time.monotonic() >= deadline:
                raise RuntimeError("Calibration timed out. Keep the rig upright and still.")
    return {}


LOOPS = {"stereo": stereo_loop, "imu": imu_loop, "raw_imu": raw_imu_loop, "imu_calibration": imu_calibration_loop}


def capture_worker(name, config, folder, anchor, stop, gate, channel, preview_enabled, display, commands, capture_gate):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with gpio_workdir():
            result = LOOPS[name](config, folder, anchor, stop, gate, channel, preview_enabled,
                                 display, commands, capture_gate)
        channel.send(("done", result))
    except Exception as error:
        logging.exception("%s worker failed", name)
        channel.send(("error", f"{name}: {error}"))
    finally:
        channel.close()
