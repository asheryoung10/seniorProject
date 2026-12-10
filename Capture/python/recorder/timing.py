import time


class RateWindow:
    """Count completed events per elapsed second, including idle time."""

    def __init__(self, now):
        self.since = now
        self.previous = 0
        self.value = None

    def sample(self, now, completed):
        elapsed = now - self.since
        if elapsed >= 1.0:
            self.value = (completed - self.previous) / elapsed
            self.since, self.previous = now, completed
            return self.value
        return None


def boot_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def epoch_anchor():
    """Sample both clocks together. The offset stays fixed for a session."""
    best = None
    for _ in range(12):
        before = boot_ns()
        epoch = time.time_ns()
        after = boot_ns()
        candidate = (after - before, (before + after) // 2, epoch)
        if best is None or candidate < best:
            best = candidate
    span, boot, epoch = best
    return {"boot_ns": boot, "epoch_ns": epoch, "sample_span_ns": span}


def epoch_offset(anchor):
    return anchor["epoch_ns"] - anchor["boot_ns"]
