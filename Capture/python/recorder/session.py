from dataclasses import asdict, dataclass
from datetime import datetime
from math import prod
import multiprocessing as mp
from pathlib import Path
import time

from .config import THUMBNAIL
from .files import sync_directory, write_json
from .recording_names import date_name
from .timing import epoch_anchor
from .workers import StereoCommands, capture_worker

CONTEXT = mp.get_context("spawn")


@dataclass
class Worker:
    process: object
    status: object
    ready: bool = False
    armed: bool = False
    started: bool = False
    result: dict | None = None
    finished: bool = False


class Session:
    def __init__(self, configurations, root: Path | None = None, *, await_display=False, preview_size=THUMBNAIL,
                 live_preview=False,
                 context=CONTEXT, worker_target=capture_worker):
        self.workers = {}
        self.error = None
        self.finished = False
        self.saved = None
        self.folder = None
        self.deadline = time.monotonic() + 25
        self.stop_deadline = None
        self.stop_event = context.Event()
        self.gate = context.Event()
        self.capture_gate = context.Event() if await_display else None
        self.anchor = epoch_anchor()
        self.preview = {name: context.Event() for name in configurations}
        self.shared = {}
        self.configurations = configurations
        self.live_preview = live_preview
        self.rates = {}
        self.camera_status = None
        self.calibration_status = None
        self.trigger_pending = False
        self.trigger_result = None
        self.commands = None
        self.imu_reset = context.Event() if root is None and ({"imu", "raw_imu"} & configurations.keys()) else None
        if "stereo" in configurations:
            stereo = configurations["stereo"]
            self.commands = StereoCommands(context.Value("i", stereo.exposure_us),
                                           context.Event() if stereo.single_shot else None, preview_size)
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)
            prefix = date_name(self.anchor["epoch_ns"] / 1e9)
            index = 0
            while True:
                self.name = f"{prefix}_{index:02d}" if index else prefix
                self.folder = root / f".{self.name}.partial"
                if not (root / self.name).exists():
                    try:
                        self.folder.mkdir()
                        break
                    except FileExistsError:
                        pass
                index += 1
        try:
            for name, config in configurations.items():
                if name == "stereo":
                    data = context.Array("B", prod(preview_size) * 2)
                    commands = self.commands
                else:
                    data = context.Array("d", 7 if name == "raw_imu" else 4)
                    commands = self.imu_reset
                self.shared[name] = data
                read, write = context.Pipe(duplex=False)
                process = context.Process(
                    target=worker_target, name=name,
                    args=(name, config, self.folder, self.anchor, self.stop_event, self.gate,
                          write, self.preview[name], data, commands,
                          self.capture_gate),
                )
                try:
                    process.start()
                except BaseException:
                    read.close()
                    raise
                finally:
                    write.close()
                self.workers[name] = Worker(process, read)
        except BaseException:
            self.close()
            raise

    @property
    def started(self):
        return bool(self.workers) and all(worker.started for worker in self.workers.values())

    @property
    def ready_for_display(self):
        return (self.capture_gate is not None and self.stop_deadline is None and not self.error
                and ("stereo" not in self.workers or self.camera_status is not None)
                and all(worker.armed for worker in self.workers.values()))

    @property
    def capture_released(self):
        return self.capture_gate is not None and self.capture_gate.is_set()

    @property
    def average_fps(self):
        stereo = self.workers.get("stereo")
        return stereo.result.get("fps") if stereo and stereo.result else None

    def release_capture(self):
        if self.ready_for_display:
            self.capture_gate.set()

    def show(self, names):
        for name, event in self.preview.items():
            if name in names:
                event.set()
            else:
                event.clear()

    def snapshot(self, name):
        worker = self.workers.get(name)
        if worker is None or not worker.started:
            return None
        data = self.shared[name]
        if not data.get_lock().acquire(False):
            return None
        try:
            return bytes(data.get_obj()) if name == "stereo" else tuple(data.get_obj()[:])
        finally:
            data.get_lock().release()

    def set_exposure(self, exposure_us):
        if self.folder is None and self.commands is not None and self.commands.fire is None:
            self.commands.exposure.value = exposure_us

    def fire_trigger(self):
        if (self.commands is not None and self.commands.fire is not None and self.workers["stereo"].started
                and not self.trigger_pending and self.stop_deadline is None):
            self.trigger_pending = True
            self.commands.fire.set()

    def reset_pose(self):
        if self.imu_reset is not None and self.stop_deadline is None:
            self.imu_reset.set()

    def stop(self):
        if self.stop_deadline is None:
            self.stop_event.set()
            self.stop_deadline = time.monotonic() + 12

    def poll(self):
        if self.finished:
            return
        for name, worker in self.workers.items():
            while not worker.finished and worker.status.poll():
                try:
                    kind, value = worker.status.recv()
                except EOFError:
                    worker.finished = True
                    self.error = self.error or f"{name} worker exited early"
                    break
                if kind == "ready":
                    worker.ready = True
                elif kind == "armed":
                    worker.armed = True
                elif kind == "started":
                    worker.started = True
                elif kind == "exposure":
                    self.camera_status = value
                elif kind == "rate":
                    self.rates[name] = value
                elif kind == "calibration_status":
                    self.calibration_status = value
                elif kind == "pulse":
                    self.trigger_pending = False
                    self.trigger_result = value
                elif kind == "done":
                    worker.finished = True
                    worker.result = value
                    if name != "imu_calibration" and not self.stop_event.is_set():
                        self.error = self.error or f"{name} worker stopped unexpectedly"
                elif kind == "error":
                    worker.finished = True
                    self.error = self.error or value
        if all(worker.ready for worker in self.workers.values()):
            self.gate.set()
        now = time.monotonic()
        if not self.started and self.stop_deadline is None and now >= self.deadline:
            self.error = self.error or "Capture startup timed out"
        if self.error:
            self.stop()
        if self.stop_deadline is not None and now >= self.stop_deadline:
            for name, worker in self.workers.items():
                if worker.process.is_alive():
                    self.error = self.error or f"{name} worker did not stop"
                    worker.process.kill()
        if any(worker.process.is_alive() for worker in self.workers.values()):
            return
        # A process can send its final status after the poll above and then exit.
        if any(not worker.finished and worker.status.poll() for worker in self.workers.values()):
            return
        for name, worker in self.workers.items():
            worker.process.join()
            if worker.process.exitcode != 0 or worker.result is None:
                self.error = self.error or f"{name} worker exited early"
            worker.process.close()
            worker.status.close()
        if self.folder is not None and self.error is None:
            if self.started:
                try:
                    self._finish_recording()
                except OSError as error:
                    self.error = f"Saving recording: {error}"
            else:
                self.error = "Recording ended before both streams produced data"
        self.finished = True

    def _finish_recording(self):
        write_json(self.folder / "session.json", {
            "format": "stereo_imu_session_v1", "status": "complete",
            "clock_anchor": self.anchor,
            "recorded_at": datetime.fromtimestamp(self.anchor["epoch_ns"] / 1e9).astimezone().isoformat(),
            "imu_timestamp": "CLOCK_BOOTTIME just before reading a complete DMP FIFO packet, mapped to Unix ns",
            "live_preview": self.live_preview,
            "stereo_timestamps": "GPIO issue and both SensorTimestamp values, mapped to Unix ns",
            "configuration": {
                name: {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()}
                for name, config in self.configurations.items()
            },
            "streams": {name: worker.result for name, worker in self.workers.items()},
        })
        sync_directory(self.folder)
        final = self.folder.parent / self.name
        self.folder.rename(final)
        self.saved = final
        sync_directory(final.parent)

    def close(self):
        self.stop()
        while not self.finished:
            self.poll()
            if not self.finished:
                time.sleep(0.02)
