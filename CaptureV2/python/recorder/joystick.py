from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
import threading


@dataclass(frozen=True)
class Reading:
    x: int
    y: int
    pressed: bool


def parse_packet(line):
    try:
        x, y, pressed = map(int, line.split(b","))
    except ValueError:
        return None
    if not (0 <= x <= 1023 and 0 <= y <= 1023 and pressed in (0, 1)):
        return None
    return Reading(1023 - x, y, bool(pressed))


class Navigation:
    def __init__(self):
        self.x_centered = self.y_centered = False
        self.released = False

    def update(self, reading):
        if reading is None:
            self.x_centered = self.y_centered = self.released = False
            return None
        press = reading.pressed and self.released
        self.released = not reading.pressed
        x_centered = 400 < reading.x < 624
        y_centered = 400 < reading.y < 624
        x_move = self.x_centered and not x_centered
        y_move = self.y_centered and not y_centered
        self.x_centered, self.y_centered = x_centered, y_centered
        if press:
            return "press"
        if y_move:
            return "up" if reading.y <= 400 else "down"
        if x_move:
            return "left" if reading.x <= 400 else "right"
        return None


class Joystick:
    def __init__(self, port=None):
        self.port = port
        self.device = None
        self.reading = None
        self.events = Queue(maxsize=32)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._listen, name="joystick")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stopped.set()
        self.thread.join()

    def actions(self):
        while True:
            try:
                yield self.events.get_nowait()
            except Empty:
                return

    def _listen(self):
        import serial

        while not self.stopped.is_set():
            ports = ([self.port] if self.port else
                     sorted(map(str, Path("/dev/serial/by-id").glob("*")))
                     + ["/dev/ttyUSB0", "/dev/ttyACM0"])
            for port in ports:
                if self.stopped.is_set():
                    return
                try:
                    with serial.Serial(port, 9600, timeout=0.1) as stream:
                        if self.stopped.wait(1.5):
                            return
                        stream.reset_input_buffer()
                        self._read_stream(stream)
                except (OSError, serial.SerialException):
                    pass
                finally:
                    self.device = self.reading = None
            self.stopped.wait(0.75)

    def _read_stream(self, stream):
        navigation = Navigation()
        buffer = b""
        self.device = stream.port
        while not self.stopped.is_set():
            part = stream.read(max(1, min(stream.in_waiting, 256)))
            *lines, buffer = (buffer + part).split(b"\n")
            if len(buffer) > 80:
                buffer = b""
            for line in lines:
                reading = parse_packet(line)
                if reading is None:
                    continue
                self.reading = reading
                action = navigation.update(reading)
                if action is not None:
                    try:
                        self.events.put_nowait(action)
                    except Full:
                        pass
