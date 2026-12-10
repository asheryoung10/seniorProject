"""Step 1 - Recording: look through the loaded stereo pairs, raw or rectified with the selected calibration."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QSplitter, QVBoxLayout, QWidget
from PySide6.QtCore import Qt

from ..state import AppState
from ..widgets import FrameBar, ImageView, StepHeader, Timeline


def epipolar_lines(image: np.ndarray, spacing: int = 25) -> np.ndarray:
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for y in range(spacing, out.shape[0], spacing):
        cv2.line(out, (0, y), (out.shape[1], y), (80, 200, 255), 1)
    return out


class PreviewTab(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.header = StepHeader('1 · Recording', 'Step through the stereo pairs held in memory. Tick "Rectified" to see them '
                                 'undistorted and row-aligned with the selected calibration: after a good calibration the same '
                                 'point lies on the same row in both images (check with the horizontal lines).')
        self.rectified = QCheckBox('Rectified (selected calibration)')
        self.lines = QCheckBox('Horizontal guide lines')
        self.info = QLabel('No recording loaded.')
        self.left, self.right = ImageView('Left camera'), ImageView('Right camera')
        self.bar = FrameBar()
        self.timeline = Timeline(lanes=[('Stereo', (90, 170, 255)), ('Gaps', (255, 90, 90)), ('IMU', (255, 180, 60))])
        self.timeline.setMinimumHeight(150)

        top = QHBoxLayout()
        for w in (self.rectified, self.lines):
            top.addWidget(w)
        top.addStretch(1); top.addWidget(self.info)
        images = QHBoxLayout(); images.addWidget(self.left); images.addWidget(self.right)
        upper = QWidget(); ul = QVBoxLayout(upper); ul.setContentsMargins(0, 0, 0, 0)
        ul.addLayout(top); ul.addLayout(images, 1); ul.addWidget(self.bar)
        split = QSplitter(Qt.Vertical); split.addWidget(upper); split.addWidget(self.timeline)
        split.setStretchFactor(0, 4); split.setStretchFactor(1, 1)
        lay = QVBoxLayout(self); lay.addWidget(self.header); lay.addWidget(split, 1)

        self.rectified.toggled.connect(self.show_frame)
        self.lines.toggled.connect(self.show_frame)
        self.bar.frameChanged.connect(self._goto)
        self.timeline.frameRequested.connect(lambda i: self.bar.set_frame(i, True))
        state.recordingLoaded.connect(self.on_recording)
        state.calibrationChanged.connect(self._calibration_changed)
        self._calibration_changed(state.calibration)

    def _calibration_changed(self, cal):
        self.rectified.setEnabled(cal is not None)
        if cal is None:
            self.rectified.setChecked(False)
        self.show_frame()

    def on_recording(self, rec):
        if rec is None:
            self.bar.set_count(0); self.left.set_image(None); self.right.set_image(None)
            self.info.setText('No recording loaded.')
            return
        self.bar.set_count(len(rec), rec.times_s())
        self.timeline.set_recording(rec)
        i = rec.info()
        self.info.setText(f"{i.get('pairs', len(rec))} pairs · {rec.duration_s:.1f} s · {rec.fps:.1f} fps · "
                          f"{rec.image_size[0]}x{rec.image_size[1]} · {len(rec.dropped_frames())} gaps"
                          + (' · IMU' if rec.imu is not None else ''))
        self.show_frame()

    def _goto(self, i: int):
        self.timeline.set_frame(i)
        self.show_frame()

    def show_frame(self, *_):
        rec = self.state.recording
        if rec is None or not len(rec):
            return
        left, right = rec.pair(self.bar.value())
        if self.rectified.isChecked() and self.state.rectifier() is not None:
            left, right = self.state.rectifier().pair(left, right)
        if self.lines.isChecked():
            left, right = epipolar_lines(left), epipolar_lines(right)
        self.left.set_image(left); self.right.set_image(right)
