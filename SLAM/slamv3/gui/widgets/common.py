"""Small widgets shared by the tabs: compact step header, elided label, flow layout, frame bar, busy bar."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLayout, QProgressBar, QPushButton, QSizePolicy, QSlider,
                               QSpinBox, QStyle, QWidget)


class ElidedLabel(QLabel):
    """Single-line label that elides instead of forcing its parent layout wider."""

    def __init__(self, text: str = '', mode: Qt.TextElideMode = Qt.ElideMiddle, parent=None):
        super().__init__(text, parent)
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(36)
        if text:
            self.setToolTip(text)

    def setText(self, text: str):
        super().setText(text)
        self.setToolTip(text)
        self.update()

    def minimumSizeHint(self) -> QSize:
        s = super().minimumSizeHint()
        return QSize(36, s.height())

    def sizeHint(self) -> QSize:
        s = super().sizeHint()
        return QSize(min(s.width(), 240), s.height())

    def paintEvent(self, _e):
        painter = QPainter(self)
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(self.text(), self._mode, max(0, rect.width()))
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rect, int(self.alignment()) | Qt.AlignVCenter, elided)


class FlowLayout(QLayout):
    """Wrapping horizontal layout so toolbars never force a window wider than a laptop screen."""

    def __init__(self, parent=None, margin: int = 0, h_spacing: int = 6, v_spacing: int = 4):
        super().__init__(parent)
        self.setContentsMargins(margin, margin, margin, margin)
        self._h = h_spacing
        self._v = v_spacing
        self._items = []

    def addItem(self, item):
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientations:
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect: QRect):
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        effective = rect.adjusted(left, top, -right, -bottom)
        x, y, line_height = effective.x(), effective.y(), 0
        for item in self._items:
            w = item.widget()
            if w is not None and w.isHidden():
                continue
            sz = item.sizeHint()
            next_x = x + sz.width() + self._h
            if next_x - self._h > effective.right() and line_height > 0:
                x = effective.x()
                y += line_height + self._v
                next_x = x + sz.width() + self._h
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), sz))
            x = next_x
            line_height = max(line_height, sz.height())
        return y + line_height - rect.y() + bottom


class StepHeader(QFrame):
    """Compact single-line header bar at the top of a tab (full explanation shown on hover)."""

    def __init__(self, title: str, text: str, parent=None):
        super().__init__(parent)
        self.setObjectName('StepHeader')
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(10)
        t = QLabel(title); t.setObjectName('StepTitle')
        self.text = ElidedLabel(text, Qt.ElideRight)
        self.text.setObjectName('StepText')
        self.setToolTip(text)
        lay.addWidget(t)
        lay.addWidget(self.text, 1)


class FrameBar(QWidget):
    """Frame slider with number box, step buttons, play button and time readout."""
    frameChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.play = QPushButton('Play'); self.play.setCheckable(True); self.play.setFixedWidth(52)
        self.prev = QPushButton('<'); self.next = QPushButton('>')
        for b in (self.prev, self.next):
            b.setFixedWidth(24); b.setAutoRepeat(True)
        self.slider = QSlider(Qt.Horizontal); self.slider.setMinimumWidth(60)
        self.spin = QSpinBox(); self.spin.setFixedWidth(68)
        self.time = QLabel('–'); self.time.setMinimumWidth(82)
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
            self.time.setText(f'{self.times[i]:.2f}s / {self.times[-1]:.1f}s')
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
        self.label = ElidedLabel('')
        self.cancel = QPushButton('Cancel'); self.cancel.clicked.connect(self.cancelRequested)
        lay.addWidget(self.bar, 1); lay.addWidget(self.label, 2); lay.addWidget(self.cancel)
        self.hide()

    def start(self, text: str = ''):
        self.bar.setValue(0); self.label.setText(text); self.cancel.setEnabled(True); self.show()

    def update_progress(self, fraction: float, text: str):
        self.bar.setValue(int(1000 * fraction)); self.label.setText(text)

    def finish(self):
        self.hide()
