"""Step 2 - Features: try the corner detector on real frames and tune it before running SLAM.

Uses the exact classes visual odometry uses (StereoFeatures, track, estimate_motion), so what is shown here is what the
tracker will get. Click the image to read the local contrast and corner strength at that pixel, which tells you where
to put the two absolute filters.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ...config import FeatureParams, TrackingParams
from ...slam.features import StereoFeatures, local_std, track
from ...slam.geometry import TrackingFailure, estimate_motion
from ..state import AppState
from ..widgets import BusyBar, ElidedLabel, FlowLayout, FrameBar, ImageView, ParamForm, StepHeader
from ..workers import Task

STEREO_NAMES = ['min_depth_m', 'max_depth_m', 'max_reprojection_px', 'pnp_reprojection_px']
GREEN, YELLOW, RED, MAGENTA, GREY = (90, 220, 110), (60, 220, 240), (70, 70, 255), (255, 80, 255), (150, 150, 150)
VIEWS = ['Rectified left image', 'Processed (what the detector sees)', 'Local contrast map (raw image)', 'Corner strength map']


def analyse(rectifier, left_raw, right_raw, features: FeatureParams, tracking: TrackingParams, target_raw=None):
    """Detect, triangulate and optionally track into a target frame. Returns a dict of everything the screen shows."""
    left, right = rectifier.pair(left_raw, right_raw)
    sf = StereoFeatures(rectifier.P_left, rectifier.P_right, features, tracking, rectifier.valid_left)
    frame = sf.prepare(left, right)
    out = dict(left=left, frame=frame, corners=len(frame.corners), stereo=len(frame.points), weak=len(frame.rejected_weak),
               flat=len(frame.rejected_flat), tracked=None, inliers=None, track_msg='')
    if target_raw is not None and len(frame.points):
        target = sf.detector.preprocess(rectifier.left(target_raw))
        start = frame.corners[frame.point_index]
        moved, ok = track(frame.image, target, start, features.track_backtrack_px)
        out.update(track_from=start[ok], track_to=moved[ok], tracked=int(ok.sum()), inlier_mask=np.zeros(int(ok.sum()), bool))
        try:
            T, mask, _ = estimate_motion(frame.points[ok], moved[ok], rectifier.K, tracking.pnp_reprojection_px)
            out.update(inliers=int(mask.sum()), inlier_mask=mask, motion_cm=100 * float(np.linalg.norm(T[:3, 3])))
            if mask.sum() < tracking.min_inliers or mask.mean() < tracking.min_inlier_ratio:
                out['track_msg'] = (f'would FAIL: needs {tracking.min_inliers} inliers and '
                                    f'{tracking.min_inlier_ratio:.0%} inlier ratio')
        except TrackingFailure as error:
            out.update(inliers=0, track_msg=f'would FAIL: {error}')
    return out


def colour_map(values: np.ndarray, top: float) -> np.ndarray:
    v = np.clip(values / max(top, 1e-12) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(v, cv2.COLORMAP_VIRIDIS)


class FeaturesTab(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.features = state.config.features
        self.tracking = state.config.tracking
        self.result = None
        self.maps = {}
        self.task = None

        self.header = StepHeader('2 · Features', 'Tune corner detection and stereo filters, then click "Use for SLAM". Green: depth · yellow: unmatched · red: weak · magenta: flat.')
        # parameters
        self.form = ParamForm(self.features)
        self.stereo_form = ParamForm(self.tracking, STEREO_NAMES)
        g1 = QGroupBox('Corner detection'); QVBoxLayout(g1).addWidget(self.form)
        g2 = QGroupBox('Stereo depth and pose'); QVBoxLayout(g2).addWidget(self.stereo_form)
        self.use = QPushButton('Use for SLAM'); self.use.setObjectName('Primary')
        self.revert = QPushButton('Revert')
        self.defaults = QPushButton('Defaults')
        self.dirty = QLabel(''); self.dirty.setWordWrap(True); self.dirty.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        side = QWidget(); sl = QVBoxLayout(side); sl.setContentsMargins(4, 4, 4, 4); sl.setSpacing(6)
        btn_row = QHBoxLayout(); btn_row.setSpacing(4); btn_row.addWidget(self.revert); btn_row.addWidget(self.defaults)
        sl.addWidget(g1); sl.addWidget(g2); sl.addWidget(self.use); sl.addLayout(btn_row)
        sl.addWidget(self.dirty); sl.addStretch(1)
        scroll = QScrollArea(); scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); scroll.setWidget(side); scroll.setWidgetResizable(True); scroll.setMinimumWidth(210)

        # image area
        self.view_mode = QComboBox(); self.view_mode.addItems(VIEWS)
        self.show_rejected = QCheckBox('Rejected'); self.show_rejected.setChecked(True)
        self.track_on = QCheckBox('Track +'); self.track_on.setChecked(True)
        self.track_k = QSpinBox(); self.track_k.setRange(1, 60); self.track_k.setValue(1)
        self.track_k.setToolTip('Tracks the green corners into a later frame and solves the pose, as odometry does. '
                                'Green lines: PnP inliers, red: outliers.')
        controls_w = QWidget()
        controls = FlowLayout(controls_w, margin=0, h_spacing=6, v_spacing=4)
        for w in (QLabel('Show'), self.view_mode, self.show_rejected, self.track_on, self.track_k):
            controls.addWidget(w)
        self.image = ImageView('Load a recording and select a calibration')
        self.bar = FrameBar()
        self.stats = QLabel(''); self.stats.setTextFormat(Qt.RichText); self.stats.setWordWrap(True)
        self.stats.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.probe = ElidedLabel('Click the image to read contrast and corner strength at a pixel.')
        centre = QWidget(); cl = QVBoxLayout(centre); cl.setContentsMargins(0, 0, 0, 0); cl.setSpacing(4)
        centre.setMinimumWidth(240)
        cl.addWidget(controls_w); cl.addWidget(self.image, 1); cl.addWidget(self.bar); cl.addWidget(self.stats); cl.addWidget(self.probe)

        # sample frames
        self.sample_n = QSpinBox(); self.sample_n.setRange(4, 60); self.sample_n.setValue(12)
        self.sample_btn = QPushButton('Test sample')
        self.busy = BusyBar()
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(['Frame', 'Corners', 'Stereo', 'Weak', 'Flat', 'Tracked', 'Inliers'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumWidth(180)
        self.sample_summary = QLabel(''); self.sample_summary.setWordWrap(True)
        self.sample_summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(4)
        row = QHBoxLayout(); row.setSpacing(4); row.addWidget(QLabel('Frames')); row.addWidget(self.sample_n); row.addWidget(self.sample_btn, 1)
        rl.addLayout(row); rl.addWidget(self.busy); rl.addWidget(self.table, 1); rl.addWidget(self.sample_summary)
        right.setMinimumWidth(200)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(scroll); split.addWidget(centre); split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([240, 480, 230])
        lay = QVBoxLayout(self); lay.setContentsMargins(6, 6, 6, 6); lay.setSpacing(4)
        lay.addWidget(self.header); lay.addWidget(split, 1)

        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(60)
        self.timer.timeout.connect(self.compute)
        self.form.changed.connect(self._features_edited)
        self.stereo_form.changed.connect(self._tracking_edited)
        for w in (self.view_mode,):
            w.currentIndexChanged.connect(self.redraw)
        self.show_rejected.toggled.connect(self.redraw)
        self.track_on.toggled.connect(self.timer.start)
        self.track_k.valueChanged.connect(self.timer.start)
        self.bar.frameChanged.connect(lambda _: self.timer.start())
        self.image.clicked.connect(self._probe)
        self.use.clicked.connect(self._use)
        self.revert.clicked.connect(self._revert)
        self.defaults.clicked.connect(self._defaults)
        self.sample_btn.clicked.connect(self._run_samples)
        self.busy.cancelRequested.connect(lambda: self.task and self.task.cancel())
        self.table.cellClicked.connect(lambda r, c: self.bar.set_frame(int(self.table.item(r, 0).text()), True))
        state.recordingLoaded.connect(self.on_recording)
        state.calibrationChanged.connect(lambda _: self.timer.start())
        state.configChanged.connect(self._update_dirty)

    # ---------- parameters ----------
    def _features_edited(self, value):
        self.features = value
        self._update_dirty(); self.timer.start()

    def _tracking_edited(self, value):
        self.tracking = value
        self._update_dirty(); self.timer.start()

    def _update_dirty(self):
        cfg = self.state.config
        stereo_same = all(getattr(cfg.tracking, n) == getattr(self.tracking, n) for n in STEREO_NAMES)
        if cfg.features == self.features and stereo_same:
            self.dirty.setText('These are the settings SLAM will use.')
            self.dirty.setStyleSheet('color:#7c9')
        else:
            self.dirty.setText('Edited: SLAM still uses its previous settings until you press "Use for SLAM".')
            self.dirty.setStyleSheet('color:#fb5')

    def _use(self):
        cfg = self.state.config
        cfg.features = self.features
        cfg.tracking = replace(cfg.tracking, **{n: getattr(self.tracking, n) for n in STEREO_NAMES})
        self.state.configChanged.emit()

    def _revert(self):
        self.features, self.tracking = self.state.config.features, self.state.config.tracking
        self.form.set_value(self.features); self.stereo_form.set_value(self.tracking)
        self._update_dirty(); self.timer.start()

    def _defaults(self):
        self.features, self.tracking = FeatureParams(), replace(self.tracking, **{n: getattr(TrackingParams(), n) for n in STEREO_NAMES})
        self.form.set_value(self.features); self.stereo_form.set_value(self.tracking)
        self._update_dirty(); self.timer.start()

    # ---------- frames ----------
    def on_recording(self, rec):
        self.table.setRowCount(0); self.sample_summary.setText('')
        if rec is None:
            self.bar.set_count(0); self.image.set_image(None); self.result = None
            return
        self.bar.set_count(len(rec), rec.times_s())
        self.bar.set_frame(len(rec) // 3)
        self._update_dirty()
        self.timer.start()

    def _target(self, i: int):
        rec = self.state.recording
        if not self.track_on.isChecked():
            return None
        return np.ascontiguousarray(rec.left[min(i + self.track_k.value(), len(rec) - 1)])

    def compute(self):
        rec, rect = self.state.recording, self.state.rectifier()
        if rec is None or rect is None:
            self.image.set_image(None)
            self.image.setText('Load a recording and select a calibration first.' if rec is None else
                               'Select a calibration (toolbar) to rectify the images first.')
            self.stats.setText('')
            return
        i = self.bar.value()
        self.result = analyse(rect, *rec.pair(i), self.features, self.tracking, self._target(i))
        self.maps = {}
        self.redraw()

    def _map(self, kind: str):
        if kind not in self.maps:
            r = self.result
            if kind == 'contrast':
                self.maps[kind] = local_std(r['left'], self.features.contrast_window)
            else:
                self.maps[kind] = cv2.cornerMinEigenVal(r['frame'].image, self.features.block_size, 3)
        return self.maps[kind]

    def redraw(self, *_):
        r = self.result
        if r is None:
            return
        frame, mode = r['frame'], self.view_mode.currentIndex()
        if mode == 0:
            base = cv2.cvtColor(r['left'], cv2.COLOR_GRAY2BGR)
        elif mode == 1:
            base = cv2.cvtColor(frame.image, cv2.COLOR_GRAY2BGR)
        elif mode == 2:
            m = self._map('contrast')
            base = colour_map(m, max(4 * max(self.features.min_local_contrast, 4), 1))
            if self.features.min_local_contrast > 0:
                base[m < self.features.min_local_contrast] //= 3
        else:
            m = self._map('strength')
            top = max(4 * self.features.min_eigenvalue, float(np.percentile(m, 99.5)))
            base = colour_map(np.sqrt(m), np.sqrt(top))
            if self.features.min_eigenvalue > 0:
                base[m < self.features.min_eigenvalue] //= 3
        img = cv2.resize(base, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)   # draw at 2x for crisp markers
        stereo = np.zeros(len(frame.corners), bool); stereo[frame.point_index] = True
        if self.show_rejected.isChecked():
            for p in frame.rejected_weak:
                self._cross(img, p, RED)
            for p in frame.rejected_flat:
                self._cross(img, p, MAGENTA)
        for p in frame.corners[~stereo]:
            cv2.circle(img, (int(2 * p[0]), int(2 * p[1])), 3, YELLOW, 1, cv2.LINE_AA)
        if r.get('tracked') is not None:
            for a, b, ok in zip(r['track_from'], r['track_to'], r['inlier_mask']):
                cv2.line(img, (int(2 * a[0]), int(2 * a[1])), (int(2 * b[0]), int(2 * b[1])), GREEN if ok else RED, 1, cv2.LINE_AA)
        for p in frame.corners[stereo]:
            cv2.circle(img, (int(2 * p[0]), int(2 * p[1])), 4, GREEN, 1, cv2.LINE_AA)
        self.image.set_image(img)
        self._show_stats()

    @staticmethod
    def _cross(img, p, colour):
        x, y = int(2 * p[0]), int(2 * p[1])
        cv2.line(img, (x - 4, y - 4), (x + 4, y + 4), colour, 1, cv2.LINE_AA)
        cv2.line(img, (x - 4, y + 4), (x + 4, y - 4), colour, 1, cv2.LINE_AA)

    def _show_stats(self):
        r = self.result
        parts = [f"<b>{r['corners']}</b> corners kept", f"<b style='color:#6d8'>{r['stereo']}</b> with stereo depth",
                 f"<span style='color:#f66'>{r['weak']}</span> weak", f"<span style='color:#f6f'>{r['flat']}</span> flat"]
        if r.get('tracked') is not None:
            k = self.track_k.value()
            parts.append(f"tracked to +{k}: {r['tracked']}")
            parts.append(f"PnP inliers <b>{r['inliers']}</b>" + (f" (moved {r['motion_cm']:.1f} cm)" if 'motion_cm' in r else ''))
            if r['track_msg']:
                parts.append(f"<span style='color:#fb5'>{r['track_msg']}</span>")
        self.stats.setText(' · '.join(parts))

    def _probe(self, x: float, y: float):
        if self.result is None:
            return
        x, y = int(x / 2), int(y / 2)          # the view shows the image at 2x
        h, w = self.result['left'].shape
        if not (0 <= x < w and 0 <= y < h):
            return
        c, s = self._map('contrast')[y, x], self._map('strength')[y, x]
        self.probe.setText(f'Pixel ({x}, {y}): local contrast {c:.1f} (filter {self.features.min_local_contrast:g}) · '
                           f'corner strength {s:.5f} (filter {self.features.min_eigenvalue:g})')

    # ---------- sample frames ----------
    def _run_samples(self):
        rec, rect = self.state.recording, self.state.rectifier()
        if rec is None or rect is None or (self.task and self.task.isRunning()):
            return
        n = self.sample_n.value()
        frames = np.linspace(0, len(rec) - 2, n).astype(int)
        features, tracking, k = self.features, self.tracking, self.track_k.value()

        def work(progress, cancelled):
            rows = []
            for m, i in enumerate(frames):
                if cancelled():
                    from ...data import Cancelled
                    raise Cancelled()
                r = analyse(rect, *rec.pair(i), features, tracking, np.ascontiguousarray(rec.left[min(i + k, len(rec) - 1)]))
                rows.append((int(i), r['corners'], r['stereo'], r['weak'], r['flat'], r['tracked'] or 0, r['inliers'] or 0))
                progress((m + 1) / len(frames), f'frame {i}')
            return rows

        self.task = Task(work, self)
        self.task.progress.connect(self.busy.update_progress)
        self.task.succeeded.connect(self._samples_done)
        for s in (self.task.succeeded, self.task.failed, self.task.cancelled_):
            s.connect(self.busy.finish)
            s.connect(lambda *_: self.sample_btn.setEnabled(True))
        self.sample_btn.setEnabled(False)
        self.busy.start('testing')
        self.task.start()

    def _samples_done(self, rows):
        self.table.setRowCount(len(rows))
        fail = self.tracking.min_inliers
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                item = QTableWidgetItem(str(v)); item.setTextAlignment(Qt.AlignCenter)
                if c == 6 and v < fail:
                    item.setForeground(Qt.red)
                self.table.setItem(r, c, item)
        a = np.array(rows)
        weak_bad = int((a[:, 6] < fail).sum())
        self.sample_summary.setText(f'Median: {np.median(a[:, 1]):.0f} corners, {np.median(a[:, 2]):.0f} with depth, '
                                    f'{np.median(a[:, 6]):.0f} PnP inliers (+{self.track_k.value()} frames). '
                                    f'{weak_bad} of {len(rows)} frames below {fail} inliers.')
