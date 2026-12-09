import math
from struct import Struct
import time

from .imu_calibration import STANDARD_GRAVITY
from .timing import boot_ns


class Imu:
    def __init__(self, config):
        self.config = config
        self.driver = None
        self.overflows = 0
        self.max_pending = 0

    def __enter__(self):
        from mpu6050 import MPU6050

        config = self.config
        try:
            self.driver = MPU6050(a_bus=config.bus, a_address=config.address,
                                  freq_divider=config.divider)
        except FileNotFoundError as error:
            raise RuntimeError(f"Missing MPU-6050 I2C device /dev/i2c-{config.bus}") from error
        try:
            result = self.driver.dmp_initialize()
            if result != 0:
                raise RuntimeError(f"DMP initialization returned {result}")
            self.packet_size = self.driver.DMP_get_FIFO_packet_size()
            if not 16 <= self.packet_size < 1024:
                raise RuntimeError(f"Unexpected DMP packet size {self.packet_size}")
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def start(self):
        self.driver.reset_FIFO()
        self.driver.set_DMP_enabled(True)

    def read(self, stop):
        # Slow dividers can take over a second per DMP sample.
        deadline = time.monotonic() + 3
        while not stop.is_set():
            count = self.driver.get_FIFO_count()
            if count >= 1024:
                self.overflows += 1
                self.driver.reset_FIFO()
            elif count >= self.packet_size:
                self.max_pending = max(self.max_pending, count // self.packet_size)
                timestamp = boot_ns()
                packet = self.driver.get_FIFO_bytes(self.packet_size)
                q = self.driver.DMP_get_quaternion(packet)
                values = (q.w, q.x, q.y, q.z)
                if not 0.8 <= math.hypot(*values) <= 1.2:
                    raise RuntimeError(f"Invalid DMP quaternion {values}")
                return timestamp, values
            if time.monotonic() >= deadline:
                raise TimeoutError("No complete DMP packet")
            stop.wait(0.001)
        return None

    def __exit__(self, exc_type, exc, traceback):
        if self.driver is not None:
            self.driver.set_DMP_enabled(False)


class RawImu:
    SAMPLE = Struct(">7h")
    PERIOD = 0.01

    def __init__(self, config):
        self.config = config
        self.next_read = 0.0

    def __enter__(self):
        from smbus import SMBus

        try:
            self.bus = SMBus(self.config.bus)
        except FileNotFoundError as error:
            raise RuntimeError(f"Missing MPU-6050 I2C device /dev/i2c-{self.config.bus}") from error
        try:
            address = self.config.address
            self.bus.write_byte_data(address, 0x6B, 0x80)  # Reset configuration left by the DMP.
            time.sleep(0.1)
            self.bus.write_byte_data(address, 0x6B, 0x01)  # Wake up with the X gyro clock.
            self.bus.write_byte_data(address, 0x1A, 0x03)  # Enable the low-pass filter.
            self.bus.write_byte_data(address, 0x19, 9)     # Divide the 1 kHz filtered rate by 10.
            self.bus.write_byte_data(address, 0x1B, 0x00)  # Gyro range ±250 deg/s.
            self.bus.write_byte_data(address, 0x1C, 0x00)  # Accelerometer range ±2 g.
            self.next_read = time.monotonic() + 0.2
        except BaseException:
            self.bus.close()
            raise
        return self

    def read(self, stop):
        if stop.wait(max(0.0, self.next_read - time.monotonic())):
            return None
        timestamp = boot_ns()
        self.next_read = max(self.next_read + self.PERIOD, time.monotonic() + self.PERIOD / 2)
        # A single burst gets the accelerometer and gyro from the same sensor update.
        data = self.bus.read_i2c_block_data(self.config.address, 0x3B, self.SAMPLE.size)
        ax, ay, az, _, gx, gy, gz = self.SAMPLE.unpack(bytes(data))
        acceleration = tuple(value * STANDARD_GRAVITY / 16384 for value in (ax, ay, az))
        gyro = tuple(math.radians(value / 131) for value in (gx, gy, gz))
        return timestamp, acceleration, gyro

    def __exit__(self, exc_type, exc, traceback):
        self.bus.close()
