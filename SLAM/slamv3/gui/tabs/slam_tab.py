"""Step 4 - Run SLAM: the pipeline runs in-process in a worker thread and every stage reports what it is doing.

Left: the stages with their status, result and time; the settings of each stage. Centre: the current odometry frame
with its tracked inliers, a live top-down plot of the trajectory (coloured by segment, loop closures in pink, the
optimised path replacing the raw one), and the dense depth map while the point cloud is built.
"""
from __future__ import annotations

import subprocess
import sys

import cv2
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTabWidget, QToolBox,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ...slam import STAGES, SlamPipeline
from ...slam.dense import colorize_depth
from ..state import AppState
from ..widgets import ElidedLabel, ImageView, ParamForm, StepHeader
from ..widgets.params import DENSE_OVERRIDES, LOOP_OVERRIDES
from ..workers import PipelineWorker

TRACKING_NAMES = ['min_inliers', 'min_inlier_ratio', 'pnp_reprojection_px', 'reference_frames', 'max_gap', 'min_init_points',
                  'use_local_map']
STATUS = {'pending': ('○', '#889'), 'running': ('▶', '#5af'), 'done': ('✓', '#6d8'), 'skipped': ('–', '#889'),
          'failed': ('✗', '#f66'), 'cancelled': ('■', '#fb5')}
SEGMENT_COLOURS = [(90, 170, 255), (255, 170, 60), (120, 220, 120), (220, 120, 255), (255, 110, 110), (90, 220, 220)]
STATE_TEXT = {'tracking': 'tracking', 'bridged': 'bridged from an older keyframe', 'local_map': 'tracked against the local map',
              'new_segment': 'NEW SEGMENT started', 'bridging': 'not posed (bridging a gap)', 'lost': 'LOST', 'initializing': 'initialising'}


def open_folder(path):
    opener = 'open' if sys.platform == 'darwin' else 'explorer' if sys.platform.startswith('win') else 'xdg-open'
    subprocess.Popen([opener, str(path)])


class SlamTab(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.worker: PipelineWorker | None = None
        self.last_run = None

        self.header = StepHeader('3 · Run SLAM', 'Run stereo visual odometry, loop closure, and dense point cloud generation; saves under <recording>/slamOutput/.')
        # ---- stages
        self.stages = QTreeWidget(); self.stages.setHeaderLabels(['', 'Stage', 'Result', 'Time'])
        self.stages.setRootIsDecorated(False); self.stages.setColumnWidth(0, 24); self.stages.setColumnWidth(1, 130)
        self.stages.setColumnWidth(3, 46)
        self.stage_items = {}
        for key, title, text in STAGES:
            item = QTreeWidgetItem(['○', title, '', '']); item.setToolTip(1, text); item.setToolTip(2, text)
            self.stages.addTopLevelItem(item)
            self.stage_items[key] = item
        self.stages.setMinimumHeight(130)
        self.overall = QProgressBar(); self.overall.setRange(0, 1000)
        self.stage_text = QLabel('Ready.'); self.stage_text.setWordWrap(True)
        self.stage_text.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        # ---- run controls
        self.ready = QLabel(''); self.ready.setWordWrap(True); self.ready.setTextFormat(Qt.RichText)
        self.ready.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.first = QSpinBox(); self.last = QSpinBox()
        self.whole = QPushButton('All')
        self.row_check = QCheckBox('Check rectification first'); self.row_check.setChecked(True)
        self.row_check.setToolTip('Stops before odometry when rectified rows do not line up (bad or wrong calibration).')
        self.run = QPushButton('Run SLAM'); self.run.setObjectName('Primary')
        self.stop = QPushButton('Stop'); self.stop.setEnabled(False)
        self.output = ElidedLabel('')
        self.open_out = QPushButton('Open folder'); self.open_out.setEnabled(False)
        self.show_result = QPushButton('Show in Results'); self.show_result.setEnabled(False)
        rc = QGroupBox('Run'); fl = QFormLayout(rc); fl.setContentsMargins(6, 6, 6, 6); fl.setSpacing(4)
        rng = QHBoxLayout(); rng.setSpacing(4); rng.addWidget(self.first, 1); rng.addWidget(QLabel('to')); rng.addWidget(self.last, 1); rng.addWidget(self.whole)
        fl.addRow(self.ready); fl.addRow('Frames', rng); fl.addRow(self.row_check)
        b = QHBoxLayout(); b.setSpacing(4); b.addWidget(self.run); b.addWidget(self.stop); fl.addRow(b)
        b = QHBoxLayout(); b.setSpacing(4); b.addWidget(self.open_out); b.addWidget(self.show_result); fl.addRow(self.output); fl.addRow(b)

        run_tab = QWidget(); rtl = QVBoxLayout(run_tab); rtl.setContentsMargins(4, 4, 4, 4); rtl.setSpacing(4)
        rtl.addWidget(rc); rtl.addWidget(self.overall); rtl.addWidget(self.stage_text); rtl.addWidget(self.stages, 1)

        # ---- settings
        cfg = state.config
        self.features_note = QLabel(''); self.features_note.setWordWrap(True)
        self.features_note.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.tracking_form = ParamForm(cfg.tracking, TRACKING_NAMES)
        self.loop_form = ParamForm(cfg.loop, overrides=LOOP_OVERRIDES)
        self.dense_form = ParamForm(cfg.dense, overrides=DENSE_OVERRIDES)
        box = QToolBox()
        tw = QWidget(); tl = QVBoxLayout(tw); tl.addWidget(self.features_note); tl.addWidget(self.tracking_form); tl.addStretch(1)
        box.addItem(tw, 'Odometry settings'); box.addItem(self.loop_form, 'Loop closure settings'); box.addItem(self.dense_form, 'Dense cloud settings')
        self.tracking_form.changed.connect(lambda v: self._set_config('tracking', v))
        self.loop_form.changed.connect(lambda v: self._set_config('loop', v))
        self.dense_form.changed.connect(lambda v: self._set_config('dense', v))

        params_scroll = QScrollArea(); params_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        params_scroll.setWidgetResizable(True); params_scroll.setWidget(box)

        left_tabs = QTabWidget()
        left_tabs.addTab(run_tab, 'Run')
        left_tabs.addTab(params_scroll, 'Parameters')
        left_tabs.setMinimumWidth(240)

        # ---- live views
        self.frame_view = ImageView('Odometry frame: green = PnP inliers, red = outliers, blue = stereo points')
        self.frame_info = ElidedLabel('')
        self.plot = pg.PlotWidget(); self.plot.setBackground((22, 24, 28)); self.plot.setAspectLocked(True)
        self.plot.setMinimumSize(160, 120)
        self.plot.showGrid(x=True, y=True, alpha=.2); self.plot.setLabel('bottom', 'x', 'm'); self.plot.setLabel('left', 'z (forward)', 'm')
        self.plot.addLegend(offset=(5, 5), labelTextSize='8pt')
        self.depth_view = ImageView('Dense depth (during the point-cloud stage)')
        self.cloud_info = ElidedLabel('')
        live_top = QSplitter(Qt.Horizontal)
        fw = QWidget(); fwl = QVBoxLayout(fw); fwl.setContentsMargins(0, 0, 0, 0); fwl.addWidget(self.frame_view, 1); fwl.addWidget(self.frame_info)
        live_top.addWidget(fw); live_top.addWidget(self.plot)
        dw = QWidget(); dwl = QVBoxLayout(dw); dwl.setContentsMargins(0, 0, 0, 0); dwl.addWidget(self.depth_view, 1); dwl.addWidget(self.cloud_info)
        live = QSplitter(Qt.Vertical); live.addWidget(live_top); live.addWidget(dw); live.setStretchFactor(0, 3); live.setStretchFactor(1, 2)

        split = QSplitter(Qt.Horizontal); split.addWidget(left_tabs); split.addWidget(live); split.setStretchFactor(1, 1)
        split.setSizes([290, 620])
        lay = QVBoxLayout(self); lay.setContentsMargins(6, 6, 6, 6); lay.setSpacing(4)
        lay.addWidget(self.header); lay.addWidget(split, 1)

        self.run.clicked.connect(self.start)
        self.stop.clicked.connect(self.cancel)
        self.whole.clicked.connect(self._whole)
        self.open_out.clicked.connect(lambda: self.last_run and open_folder(self.last_run.path))
        state.recordingLoaded.connect(self.on_recording)
        state.calibrationChanged.connect(lambda _: self._update_ready())
        state.configChanged.connect(self._config_from_state)
        self._config_from_state()

    # ---------- settings ----------
    def _set_config(self, group: str, value):
        setattr(self.state.config, group, value)

    def _config_from_state(self):
        cfg = self.state.config
        self.tracking_form.set_value(cfg.tracking); self.loop_form.set_value(cfg.loop); self.dense_form.set_value(cfg.dense)
        f = cfg.features
        filters = []
        if f.min_eigenvalue > 0:
            filters.append(f'corner strength ≥ {f.min_eigenvalue:g}')
        if f.min_local_contrast > 0:
            filters.append(f'local contrast ≥ {f.min_local_contrast:g}')
        if f.grid_cols and f.grid_rows:
            filters.append(f'{f.grid_cols}×{f.grid_rows} grid')
        self.features_note.setText(f'Features (from step 2): up to {f.max_corners} corners, quality {f.quality_level:g}, '
                                   f'CLAHE {f.clahe_clip:g}' + (', ' + ', '.join(filters) if filters else ', no texture filters') +
                                   f'. Stereo depth {cfg.tracking.min_depth_m:g}–{cfg.tracking.max_depth_m:g} m.')
        self._update_ready()

    def on_recording(self, rec):
        n = len(rec) if rec is not None else 0
        for w in (self.first, self.last):
            w.setRange(0, max(n - 1, 0))
        self._whole()
        self._update_ready()

    def _whole(self):
        self.first.setValue(0); self.last.setValue(self.last.maximum())

    def _update_ready(self):
        rec, cal = self.state.recording, self.state.calibration
        problems = []
        if rec is None:
            problems.append('select a recording')
        if cal is None:
            problems.append('select a calibration')
        elif rec is not None and tuple(cal.image_size) != rec.image_size:
            problems.append(f'calibration is for {cal.image_size[0]}x{cal.image_size[1]} images, recording is {rec.image_size[0]}x{rec.image_size[1]}')
        running = self.worker is not None and self.worker.isRunning()
        if problems:
            self.ready.setText('<span style="color:#fb5">To run: ' + '; '.join(problems) + '.</span>')
        else:
            self.ready.setText(f'<b>{rec.name}</b> with calibration <b>{cal.name}</b>')
        self.run.setEnabled(not problems and not running)

    # ---------- run ----------
    def start(self):
        rec, cal = self.state.recording, self.state.calibration
        cfg = self.state.config
        cfg.first_frame, cfg.last_frame = self.first.value(), self.last.value()
        try:
            pipeline = SlamPipeline(rec, cal, cfg, check_rows=self.row_check.isChecked())
        except ValueError as error:
            QMessageBox.warning(self, 'Run SLAM', str(error))
            return
        self._reset_views()
        self.worker = w = PipelineWorker(pipeline, self)
        w.stage.connect(self._stage); w.progress.connect(self._progress); w.frame.connect(self._frame)
        w.loop.connect(self._loop); w.optimized.connect(self._optimized); w.dense.connect(self._dense)
        w.succeeded.connect(self._done); w.failed.connect(self._failed); w.cancelled_.connect(self._cancelled)
        for s in (w.succeeded, w.failed, w.cancelled_):
            s.connect(self._finished)
        self.run.setEnabled(False); self.stop.setEnabled(True)
        self.open_out.setEnabled(False); self.show_result.setEnabled(False)
        self.output.setText('')
        w.start()

    def cancel(self):
        if self.worker is not None:
            self.worker.cancel()
            self.stage_text.setText('Stopping…')

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _reset_views(self):
        for key, item in self.stage_items.items():
            enabled = {'rectify': self.row_check.isChecked(), 'loops': self.state.config.loop.enabled,
                       'dense': self.state.config.dense.enabled}.get(key, True)
            self._set_item(item, 'pending' if enabled else 'skipped', '' if enabled else 'off', '')
        self.overall.setValue(0)
        self.plot.clear()
        self.plot.addLegend(offset=(5, 5), labelTextSize='8pt')
        self.segment_curves, self.loop_items, self.points = {}, [], []
        self.loops = []
        self.optimized_curve = None
        self.frame_view.set_image(None); self.depth_view.set_image(None)
        self.frame_info.setText(''); self.cloud_info.setText('')

    @staticmethod
    def _set_item(item, status, summary, seconds):
        icon, colour = STATUS.get(status, ('?', '#ccc'))
        item.setText(0, icon); item.setForeground(0, pg.mkColor(colour))
        item.setText(2, summary); item.setToolTip(2, summary)
        item.setText(3, seconds)

    def _stage(self, d):
        item = self.stage_items.get(d['stage'])
        if item is None:
            return
        secs = f"{d['seconds']:.1f}s" if d.get('seconds') is not None else ''
        self._set_item(item, d['status'], d.get('summary', ''), secs)
        if d['status'] == 'running':
            self.running_stage = d['stage']
            self.stage_text.setText(dict((k, t) for k, t, _ in STAGES)[d['stage']] + ': ' + dict((k, x) for k, _, x in STAGES)[d['stage']])

    def _progress(self, d):
        self.overall.setValue(int(1000 * d['overall']))
        title = dict((k, t) for k, t, _ in STAGES)[d['stage']]
        self.stage_text.setText(f"{title}: {d['text']}")

    def _frame(self, r):
        if r.image is not None:
            img = cv2.cvtColor(r.image, cv2.COLOR_GRAY2BGR)
            for pts, colour, rad in ((r.stereo_pixels, (255, 160, 60), 2), (r.outlier_pixels, (70, 70, 255), 3), (r.inlier_pixels, (90, 220, 110), 3)):
                if pts is not None:
                    for p in pts:
                        cv2.circle(img, (int(p[0]), int(p[1])), rad, colour, 1, cv2.LINE_AA)
            self.frame_view.set_image(img)
        state = STATE_TEXT.get(r.state, r.state)
        self.frame_info.setText(f'frame {r.index} · {state} · segment {r.segment} · {r.corners} corners, {r.stereo_points} with depth, '
                                f'{r.inliers} inliers' + (f' · {r.reprojection_px:.2f} px' if r.reprojection_px else '')
                                + (f' · {r.message}' if r.message else ''))
        self._update_path()

    def _update_path(self):
        pts = self.worker.trajectory_points
        if not pts:
            return
        segs = {}
        for f, s, xyz in pts:
            segs.setdefault(s, []).append(xyz)
        for s, xyz in segs.items():
            a = np.array(xyz)
            if s not in self.segment_curves:
                c = SEGMENT_COLOURS[s % len(SEGMENT_COLOURS)]
                self.segment_curves[s] = self.plot.plot(pen=pg.mkPen(c, width=2), name=f'segment {s} (own origin)')
            self.segment_curves[s].setData(a[:, 0], a[:, 2])

    def _loop(self, d):
        self.loops.append((d['a'], d['b']))
        self.stage_text.setText(f"Loop closure: verified loop between frames {d['a']} and {d['b']} ({len(self.loops)} so far)")

    def _optimized(self, d):
        poses, pieces = d['poses'], d['pieces']
        for c in self.segment_curves.values():
            c.setPen(pg.mkPen((110, 110, 120), width=1, style=Qt.DashLine))
        frames = sorted(poses)
        by_piece = {}
        for f in frames:
            by_piece.setdefault(pieces[f], []).append(poses[f][:3, 3])
        for p, xyz in sorted(by_piece.items()):
            a = np.array(xyz)
            c = SEGMENT_COLOURS[p % len(SEGMENT_COLOURS)]
            self.plot.plot(a[:, 0], a[:, 2], pen=pg.mkPen(c, width=2.5), name=f'map piece {p} after loop closure ({len(a)} frames)')
        for a, b in self.loops:
            if a in poses and b in poses and pieces[a] == pieces[b]:
                pa, pb = poses[a][:3, 3], poses[b][:3, 3]
                self.plot.plot([pa[0], pb[0]], [pa[2], pb[2]], pen=pg.mkPen((255, 100, 200), width=1))

    def _dense(self, d):
        if d.get('depth') is not None:
            self.depth_view.set_image(colorize_depth(d['depth'], self.state.config.dense.min_depth_m, self.state.config.dense.max_depth_m))
        n = d.get('points')
        self.cloud_info.setText(f"dense frame {d['frame']}" + (f' · {len(n):,} points kept from this frame' if n is not None else ''))

    def _done(self, result):
        self.last_run = result.run
        self.overall.setValue(1000)
        s = result.stats
        self.stage_text.setText(f"Finished: {s['posed_frames']} frames posed, {s['loops']} loops, path {s['path_length_m']:.1f} m"
                                + (f", {s['cloud_points']:,} cloud points" if 'cloud_points' in s else ''))
        if result.run is not None:
            self.output.setText(f'Saved to {result.run.path}')
            self.open_out.setEnabled(True); self.show_result.setEnabled(True)
            self.state.runsChanged.emit()

    def _failed(self, message):
        item = self.stage_items.get(getattr(self, 'running_stage', ''))
        if item is not None and item.text(0) != STATUS['failed'][0]:
            self._set_item(item, 'failed', message, '')
        self.stage_text.setText(f'<span style="color:#f66">Failed: {message}</span>')
        QMessageBox.warning(self, 'SLAM', message)

    def _cancelled(self):
        item = self.stage_items.get(getattr(self, 'running_stage', ''))
        if item is not None:
            self._set_item(item, 'cancelled', 'stopped', '')
        self.stage_text.setText('Stopped. Nothing was saved.')

    def _finished(self, *_):
        self.stop.setEnabled(False)
        self._update_ready()
