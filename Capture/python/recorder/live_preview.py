"""Process lifecycle and latest-frame transport for live stereo modes."""
import logging
import os
import signal
import time

from .gpio import gpio_workdir


def live_worker(name, capture, args, stop, pixels, state, status):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Small vision solves and the separate display process benefit from the
    # vision process keeping its numerical libraries to one thread.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with status:
        try:
            with gpio_workdir():
                capture(*args, stop, pixels, state)
        except Exception as error:
            logging.exception("%s failed", name)
            status.send(str(error))


class LivePreview:
    def __init__(self, context, name):
        self.context = context
        self.name = name
        self.process = None
        self.selected = 0
        self.stop_deadline = None
        self.message = ""
        self.frame = None
        self.frame_id = 0

    @property
    def active(self):
        return self.process is not None

    def launch(self, capture, args, byte_count, initial_state):
        self.stop_event = self.context.Event()
        self.pixels = self.context.Array("B", byte_count)
        # The final shared value is a frame generation counter, initially zero.
        self.state = self.context.RawArray("i", (*initial_state, 0))
        read, write = self.context.Pipe(duplex=False)
        process = self.context.Process(
            target=live_worker, name=self.name.lower().replace(" ", "-"),
            args=(self.name, capture, args, self.stop_event, self.pixels, self.state, write))
        try:
            process.start()
        except BaseException:
            read.close()
            raise
        finally:
            write.close()
        self.status = read
        self.process = process
        self.selected = 0
        self.stop_deadline = None
        self.message = ""
        self.frame = None
        self.frame_id = 0

    def latest(self):
        if not self.active or not self.pixels.get_lock().acquire(False):
            return None
        try:
            *state, generation = self.state[:]
            if generation != self.frame_id:
                self.frame = bytes(self.pixels.get_obj())
                self.frame_id = generation
            return state
        finally:
            self.pixels.get_lock().release()

    def stop(self):
        if self.active and self.stop_deadline is None:
            self.stop_event.set()
            self.stop_deadline = time.monotonic() + 8

    def finish_if_exited(self):
        if not self.active:
            return False
        if self.stop_deadline is not None and time.monotonic() >= self.stop_deadline and self.process.is_alive():
            self.process.kill()
        if self.process.is_alive():
            return False
        self.process.join()
        try:
            self.message = self.status.recv() if self.status.poll() else ""
        except EOFError:
            self.message = ""
        if not self.message:
            stopped = self.stop_deadline is not None and self.process.exitcode == 0
            self.message = f"{self.name} {'stopped' if stopped else 'exited early'}"
        self.status.close()
        self.process.close()
        self.process = None
        self.stop_deadline = None
        self.selected = 0
        self.frame = None
        return True

    def close(self):
        self.stop()
        while self.active:
            self.finish_if_exited()
            if self.active:
                time.sleep(0.02)
