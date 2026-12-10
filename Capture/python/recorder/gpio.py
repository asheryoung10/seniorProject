from contextlib import chdir, contextmanager
from tempfile import TemporaryDirectory


@contextmanager
def gpio_workdir():
    # lgpio creates a process-local notification FIFO with a fixed name in cwd.
    with TemporaryDirectory(prefix="recorder-gpio-") as directory, chdir(directory):
        yield
