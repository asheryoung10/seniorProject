"""Scrollable, zoomable recording timeline: one lane per data stream, IMU angles below, a draggable playhead.

Default lanes (seconds from the first stereo pair on x):
  Stereo   one tick per stereo pair
  Gaps     pairs that came more than 1.5x the normal interval after the previous one (dropped frames)
  IMU      one tick per IMU sample
  In map   pairs that have a pose in the selected SLAM run
Other screens add their own lanes (e.g. checkerboard found / used). Wheel zooms, drag pans, click or drag the yellow
line to jump to a frame.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

DEFAULT_LANES = [('Stereo', (90, 170, 255)), ('Gaps', (255, 90, 90)), ('IMU', (255, 180, 60)), ('In map', (80, 220, 120))]


class Timeline(QWidget):
    frameRequested = Signal(int)

    def __init__(self, lanes=DEFAULT_LANES, show_imu: bool = True, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True)
        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground((22, 24, 28))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.glw)
        self.lanes_plot = self.glw.addPlot(row=0, col=0)
        self.plots = [self.lanes_plot]
        self.lane_y = {name: len(lanes) - 1 - k for k, (name, _) in enumerate(lanes)}
        self.colours = dict(lanes)
        p = self.lanes_plot
        p.getAxis('left').setTicks([[(y, n) for n, y in self.lane_y.items()]])
        p.setYRange(-.6, len(lanes) - .4, padding=0)
        self.items = {}
        for name, colour in lanes:
            it = pg.ScatterPlotItem(symbol='|', size=14, pen=pg.mkPen(colour, width=1), brush=None)
            p.addItem(it)
            self.items[name] = it
        self.angles = None
        if show_imu:
            self.angles = self.glw.addPlot(row=1, col=0)
            self.plots.append(self.angles)
            self.glw.ci.layout.setRowStretchFactor(0, 3)
            self.glw.ci.layout.setRowStretchFactor(1, 2)
            self.angles.setXLink(p)
            self.angles.setLabel('bottom', 'time', 's')
            self.angles.setLabel('left', 'IMU', 'deg')
            self.angles.addLegend(offset=(5, 5), labelTextSize='8pt')
            self.curves = [self.angles.plot(pen=pg.mkPen(c, width=1.4), name=n)
                           for n, c in (('roll', (255, 120, 120)), ('pitch', (120, 255, 140)), ('yaw', (140, 170, 255)))]
            p.getAxis('bottom').setStyle(showValues=False)
        else:
            p.setLabel('bottom', 'time', 's')
        for q in self.plots:
            q.showGrid(x=True, y=False, alpha=.15)
            q.setMouseEnabled(x=True, y=False)
            q.setMenuEnabled(False)
            q.hideButtons()
        self.heads = []
        for q in self.plots:
            h = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen((255, 230, 80), width=2))
            q.addItem(h)
            h.sigDragged.connect(self._dragged)
            self.heads.append(h)
        p.scene().sigMouseClicked.connect(self._clicked)
        self.t = np.zeros(0)
        self.t0 = 0

    # ---------- data ----------
    def set_times(self, stereo_ns: np.ndarray):
        self.t0 = int(stereo_ns[0]) if len(stereo_ns) else 0
        self.t = (np.asarray(stereo_ns, np.int64) - self.t0) / 1e9
        for name in self.items:
            self.set_lane(name, [])
        if len(self.t):
            self.lanes_plot.setXRange(self.t[0], self.t[-1], padding=.01)

    def set_recording(self, recording):
        self.set_times(recording.times_ns)
        if 'Stereo' in self.items:
            self.set_lane('Stereo', np.arange(len(recording)))
        if 'Gaps' in self.items:
            self.set_lane('Gaps', recording.dropped_frames())
        if self.angles is not None:
            if recording.imu is not None:
                ti = (recording.imu.times_ns - self.t0) / 1e9
                if 'IMU' in self.items:
                    self.items['IMU'].setData(ti, np.full(len(ti), self.lane_y['IMU']))
                e = recording.imu.euler_deg()
                for c, y in zip(self.curves, e.T):
                    c.setData(ti, y - y[0] if c is self.curves[2] else y)
            else:
                for c in self.curves:
                    c.setData([], [])
        self.set_frame(0)

    def set_lane(self, name: str, frames, brushes=None):
        """Ticks at the given frame indices; `brushes`: optional per-tick colours (r, g, b)."""
        frames = np.asarray(frames, int)
        x = self.t[frames] if len(frames) and len(self.t) else np.zeros(0)
        y = np.full(len(x), self.lane_y[name])
        if brushes is not None:
            self.items[name].setData(x, y, pen=[pg.mkPen(c, width=1) for c in brushes])
        else:
            self.items[name].setData(x, y, pen=pg.mkPen(self.colours[name], width=1))

    # ---------- playhead ----------
    def set_frame(self, i: int):
        if not len(self.t):
            return
        i = int(np.clip(i, 0, len(self.t) - 1))
        for h in self.heads:
            h.blockSignals(True); h.setValue(self.t[i]); h.blockSignals(False)
        lo, hi = self.lanes_plot.viewRange()[0]
        if not lo <= self.t[i] <= hi:
            w = hi - lo
            self.lanes_plot.setXRange(self.t[i] - w / 2, self.t[i] + w / 2, padding=0)

    def _index(self, x: float) -> int:
        return int(np.clip(np.searchsorted(self.t, x), 0, len(self.t) - 1)) if len(self.t) else 0

    def _dragged(self, line):
        for h in self.heads:
            if h is not line:
                h.setValue(line.value())
        self.frameRequested.emit(self._index(line.value()))

    def _clicked(self, ev):
        for p in self.plots:
            if p.sceneBoundingRect().contains(ev.scenePos()):
                self.frameRequested.emit(self._index(p.vb.mapSceneToView(ev.scenePos()).x()))
                return
