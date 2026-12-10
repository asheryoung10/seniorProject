"""Background work for the GUI: library calls run in a QThread; results come back through Qt signals.

`Task` runs any function `fn(progress, cancelled)` (the library's progress/cancel convention). `PipelineWorker` runs a
SlamPipeline and forwards its events, throttling the per-frame ones so the window stays responsive.
"""
from __future__ import annotations

import threading
import time
import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

from ..data import Cancelled


class Task(QThread):
    progress = Signal(float, str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled_ = Signal()

    def __init__(self, fn: Callable[[Callable, Callable], Any], parent=None):
        super().__init__(parent)
        self.fn = fn
        self._cancel = threading.Event()
        self._last = 0.0

    def cancel(self):
        self._cancel.set()

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def _progress(self, fraction: float, text: str):
        now = time.time()
        if now - self._last > .05 or fraction >= 1:
            self._last = now
            self.progress.emit(float(fraction), text)

    def run(self):
        try:
            result = self.fn(self._progress, self.is_cancelled)
        except Cancelled:
            self.cancelled_.emit()
        except Exception as error:   # shown to the user; the traceback goes to the terminal
            traceback.print_exc()
            self.failed.emit(f'{type(error).__name__}: {error}')
        else:
            self.succeeded.emit(result)


class PipelineWorker(QThread):
    stage = Signal(dict)
    progress = Signal(dict)
    frame = Signal(object)          # latest odometry FrameResult (at most ~12 per second)
    loop = Signal(dict)
    optimized = Signal(dict)
    dense = Signal(dict)            # latest dense frame (at most ~5 per second)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled_ = Signal()

    def __init__(self, pipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self._last = {}
        self.trajectory_points: list = []      # (frame, segment, xyz) of every posed odometry frame

    def cancel(self):
        self.pipeline.cancel()

    def _throttled(self, key: str, interval: float) -> bool:
        now = time.time()
        if now - self._last.get(key, 0) >= interval:
            self._last[key] = now
            return True
        return False

    def _event(self, kind: str, data: dict):
        if kind == 'frame':
            r = data['result']
            if r.pose is not None:
                self.trajectory_points.append((r.index, r.segment, r.pose[:3, 3].copy()))
            if self._throttled('frame', 1 / 12):
                self.frame.emit(r)
        elif kind == 'progress':
            if self._throttled('progress', .05) or data['fraction'] >= 1:
                self.progress.emit(data)
        elif kind == 'stage':
            self.stage.emit(data)
        elif kind == 'loop':
            self.loop.emit(data)
        elif kind == 'optimized':
            self.optimized.emit(data)
        elif kind == 'dense':
            if self._throttled('dense', .2):
                self.dense.emit(data)

    def run(self):
        self.pipeline.emit = self._event
        try:
            result = self.pipeline.run()
        except Cancelled:
            self.cancelled_.emit()
        except Exception as error:
            traceback.print_exc()
            self.failed.emit(f'{type(error).__name__}: {error}')
        else:
            self.succeeded.emit(result)
