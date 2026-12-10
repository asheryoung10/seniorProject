"""Small widgets shared by the tabs: step header, frame bar, busy bar."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSlider, QSpinBox, QVBoxLayout,
                               QWidget)


class StepHeader(QFrame):
    """Title and one-paragraph explanation at the top of a tab, so each step says what it is for."""

    def __init__(self, title: str, text: str, parent=None):
        super().__init__(parent)
        self.setObjectName('StepHeader')
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(2)
        t = QLabel(title); t.setObjectName('StepTitle')
        self.text = QLabel(text); self.text.setWordWrap(True); self.text.setObjectName('StepText')
        lay.addWidget(t); lay.addWidget(self.text)


class FrameBar(QWidget):
    """Frame slider with number box, step buttons, play button and time readout."""
    frameChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.play = QPushButton('Play'); self.play.setCheckable(True); self.play.setFixedWidth(60)
        self.prev = QPushButton('<'); self.next = QPushButton('>')
        for b in (self.prev, self.next):
            b.setFixedWidth(28); b.setAutoRepeat(True)
        self.slider = QSlider(Qt.Horizontal)
        self.spin = QSpinBox(); self.spin.setFixedWidth(80)
        self.time = QLabel('–'); self.time.setMinimumWidth(110)
        for w in (self.play, self.prev, self.slider, self.next, self.spin, self.time):
            lay.addWidget(w)
        lay.setStretch(2, 1)
        self.times = None
        self.timer = QTimer(self); self.timer.setInterval(33)
        self.timer.timeout.connect(lambda: self.set_frame(self.value() + 1 if self.value() < self.slider.maximum() else 0, True))
        self.play.toggled.connect(lambda on: self.timer.start() if on else self.timer.stop())
        self.prev.clicked.connect(lambda: self.set_frame(self.value() - 1, True))
        self.next.clicked.connect(lambda: self.set_frame(self.value() + 1, True))
        self.slider.valueChanged.connect(lambda v: self.set_frame(v, True))
        self.spin.valueChanged.connect(lambda v: self.set_frame(v, True))
        self.set_count(0)

    def set_count(self, n: int, times_s=None):
        self.times = times_s
        self.play.setChecked(False)
        for w in (self.slider, self.spin):
            w.blockSignals(True); w.setRange(0, max(n - 1, 0)); w.setValue(0); w.blockSignals(False)
        self.setEnabled(n > 0)
        self._label(0)

    def value(self) -> int:
        return self.slider.value()

    def set_frame(self, i: int, emit: bool = False):
        i = max(0, min(int(i), self.slider.maximum()))
        for w in (self.slider, self.spin):
            w.blockSignals(True); w.setValue(i); w.blockSignals(False)
        self._label(i)
        if emit:
            self.frameChanged.emit(i)

    def _label(self, i: int):
        if self.times is not None and len(self.times):
            self.time.setText(f'{self.times[i]:7.2f} s / {self.times[-1]:.1f} s')
        else:
            self.time.setText('–')


class BusyBar(QWidget):
    """Progress bar + message + Cancel button for a background Task."""
    cancelRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.bar = QProgressBar(); self.bar.setRange(0, 1000); self.bar.setTextVisible(False); self.bar.setFixedHeight(10)
        self.label = QLabel('')
        self.cancel = QPushButton('Cancel'); self.cancel.clicked.connect(self.cancelRequested)
        lay.addWidget(self.bar, 1); lay.addWidget(self.label, 2); lay.addWidget(self.cancel)
        self.hide()

    def start(self, text: str = ''):
        self.bar.setValue(0); self.label.setText(text); self.cancel.setEnabled(True); self.show()

    def update_progress(self, fraction: float, text: str):
        self.bar.setValue(int(1000 * fraction)); self.label.setText(text)

    def finish(self):
        self.hide()
