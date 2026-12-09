"""Step 2 - Calibration: pick a saved calibration, or make one from a checkerboard recording.

Making one is three steps on this screen:
  1. Find the board: OpenCV searches every n-th frame (in the background). Each frame is labelled clean / distorted /
     not found, and the left/right views show exactly what OpenCV found (and, optionally, the image it searched).
  2. Choose frames: clean frames are ticked automatically; untick any that look wrong. Coverage tells you whether the
     views are varied enough to calibrate the lenses.
  3. Calibrate and save: the result is checked (board squares in 3D, rectified row alignment) before you save it.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea,
                               QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ...calibration import (BoardSpec, Rectifier, StereoCalibration, calibrate_full, calibrate_keep_lens, coverage,
                            detect_frames, detect_pair, draw, recommend, validate)
from ...calibration.checkerboard import corner_heatmap
from ..state import CALIBRATIONS, AppState
from ..widgets import BusyBar, FrameBar, ImageView, StepHeader, Timeline
from ..workers import Task
from .preview_tab import epipolar_lines

LABEL_COLOURS = {'both clean': (90, 220, 120), 'left only': (240, 200, 80), 'right only': (240, 200, 80),
                 'found, not clean': (255, 150, 60), 'no board': (120, 120, 130)}
METHODS = [('auto', 'Automatic (recommended)'), ('full', 'Full: lenses + stereo pose from the board'),
           ('keep_lens', 'Keep lenses: stereo pose + depth scale only')]


def calibration_text(cal: StereoCalibration, path: Path | None = None) -> str:
    s = cal.summary()
    meta = cal.metadata or {}
    lines = [f"<b>{cal.name}</b>", f"baseline {s['baseline_cm']} cm · fx {s['fx_left']} px · image {cal.image_size[0]}x{cal.image_size[1]}",
             f"rectified focal {cal.K_rect[0, 0]:.1f} px · disparity offset {cal.right_shift_px:.2f} px"]
    if meta.get('status'):
        lines.append(f"made by: {meta['status']}" + (f" on {meta['calibrated_at']}" if meta.get('calibrated_at') else ''))
    rep = meta.get('report', {})
    if 'square_mm' in rep:
        q = rep['square_mm']
        lines.append(f"board squares in 3D: {q['median']:.1f} mm (true {q['true']:.0f}), p10-p90 {q['p10']:.1f}-{q['p90']:.1f}")
    if 'row_check' in rep:
        r = rep['row_check']
        lines.append(f"rectified rows: {r['median_abs_dv_px']:.2f} px median · {'OK' if r['ok'] else 'NOT OK'}")
    if meta.get('note'):
        lines.append(f"<i>{meta['note']}</i>")
    if path is not None:
        lines.append(f"<span style='color:#889'>{path}</span>")
    return '<br>'.join(lines)


class CalibrationTab(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.detections: dict[int, object] = {}       # frame -> PairDetection (searched frames)
        self.selected: set[int] = set()
        self.live = None                               # detection of the current frame if it was not searched
        self.result = None
        self.task = None

        self.header = StepHeader('2 · Calibration', 'SLAM needs a stereo calibration so it can rectify image pairs and turn '
                                 'disparity into depth. Pick a saved one on the left and press "Use for SLAM", or make a new one '
                                 'from a checkerboard recording: find the board, look at what OpenCV detected in each frame, keep '
                                 'only good frames, then calibrate.')
        # ---- saved calibrations
        self.saved = QListWidget()
        self.saved_info = QLabel(''); self.saved_info.setWordWrap(True); self.saved_info.setTextFormat(Qt.RichText)
        self.use_saved = QPushButton('Use for SLAM'); self.use_saved.setObjectName('Primary')
        self.import_btn = QPushButton('Import…')
        g0 = QGroupBox('Saved calibrations'); l0 = QVBoxLayout(g0)
        l0.addWidget(self.saved); l0.addWidget(self.saved_info)
        row = QHBoxLayout(); row.addWidget(self.use_saved); row.addWidget(self.import_btn); l0.addLayout(row)

        # ---- step 1
        self.sq_x = QSpinBox(); self.sq_x.setRange(3, 20); self.sq_x.setValue(5)
        self.sq_y = QSpinBox(); self.sq_y.setRange(3, 20); self.sq_y.setValue(5)
        self.sq_mm = QDoubleSpinBox(); self.sq_mm.setRange(5, 500); self.sq_mm.setValue(212); self.sq_mm.setSuffix(' mm')
        self.grid_err = QDoubleSpinBox(); self.grid_err.setRange(.05, 5); self.grid_err.setValue(.5); self.grid_err.setSingleStep(.05)
        self.grid_err.setSuffix(' px')
        self.grid_err.setToolTip('A detection is clean when its corners lie on a flat regular grid within this (RMS, after '
                                 'undistorting with the lens model below). Cut-off or bent detections fail.')
        self.step = QSpinBox(); self.step.setRange(1, 100); self.step.setValue(5)
        self.base = QComboBox()
        self.base.setToolTip('Lens model used to undistort corners for the grid check, and the lenses kept by "Keep lenses".')
        self.find = QPushButton('Find board in recording')
        g1 = QGroupBox('1 · Find the board'); f1 = QFormLayout(g1)
        sq = QHBoxLayout(); sq.addWidget(self.sq_x); sq.addWidget(QLabel('×')); sq.addWidget(self.sq_y)
        f1.addRow('Squares', sq); f1.addRow('Square size', self.sq_mm); f1.addRow('Grid tolerance', self.grid_err)
        f1.addRow('Search every', self.step); f1.addRow('Lens model', self.base); f1.addRow(self.find)

        # ---- step 2
        self.sel_clean = QPushButton('Tick all clean'); self.sel_none = QPushButton('Untick all')
        self.coverage = QLabel('No frames searched yet.'); self.coverage.setWordWrap(True)
        self.heatmap = ImageView('', (200, 125))
        g2 = QGroupBox('2 · Choose frames'); l2 = QVBoxLayout(g2)
        row = QHBoxLayout(); row.addWidget(self.sel_clean); row.addWidget(self.sel_none); l2.addLayout(row)
        l2.addWidget(self.coverage); l2.addWidget(QLabel('Where the ticked boards are in the left image:')); l2.addWidget(self.heatmap)

        # ---- step 3
        self.method = QComboBox()
        for key, text in METHODS:
            self.method.addItem(text, key)
        self.recommendation = QLabel(''); self.recommendation.setWordWrap(True)
        self.calibrate = QPushButton('Calibrate'); self.calibrate.setObjectName('Primary')
        self.report = QLabel(''); self.report.setWordWrap(True); self.report.setTextFormat(Qt.RichText)
        self.name = QLineEdit(); self.name.setPlaceholderText('name')
        self.save = QPushButton('Save and use for SLAM'); self.save.setEnabled(False)
        g3 = QGroupBox('3 · Calibrate and save'); l3 = QVBoxLayout(g3)
        l3.addWidget(self.method); l3.addWidget(self.recommendation); l3.addWidget(self.calibrate); l3.addWidget(self.report)
        row = QHBoxLayout(); row.addWidget(self.name); row.addWidget(self.save); l3.addLayout(row)
        self.busy = BusyBar()

        side = QWidget(); sl = QVBoxLayout(side)
        for w in (g0, g1, g2, g3, self.busy):
            sl.addWidget(w)
        sl.addStretch(1)
        scroll = QScrollArea(); scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); scroll.setWidget(side); scroll.setWidgetResizable(True); scroll.setMinimumWidth(360)

        # ---- centre: what OpenCV sees
        self.mode = QComboBox(); self.mode.addItems(['Board detection', 'Rectified with the new calibration'])
        self.mode.model().item(1).setEnabled(False)
        self.searched = QCheckBox('Show the image OpenCV searches (normalised, inverted)')
        self.use_frame = QCheckBox('Use this frame'); self.use_frame.setEnabled(False)
        self.frame_status = QLabel('')
        controls = QHBoxLayout()
        for w in (self.mode, self.searched):
            controls.addWidget(w)
        controls.addStretch(1); controls.addWidget(self.frame_status); controls.addWidget(self.use_frame)
        self.left, self.right = ImageView('Left'), ImageView('Right')
        images = QHBoxLayout(); images.addWidget(self.left); images.addWidget(self.right)
        self.bar = FrameBar()
        self.timeline = Timeline(lanes=[('Stereo', (90, 170, 255)), ('Board', (90, 220, 120)), ('Ticked', (255, 230, 80))],
                                 show_imu=False)
        self.timeline.setMinimumHeight(110); self.timeline.setMaximumHeight(170)
        centre = QWidget(); cl = QVBoxLayout(centre); cl.setContentsMargins(0, 0, 0, 0)
        cl.addLayout(controls); cl.addLayout(images, 1); cl.addWidget(self.bar); cl.addWidget(self.timeline)

        # ---- right: searched frames
        self.frames = QListWidget()
        self.frames_label = QLabel('Searched frames (tick = use)')
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.frames_label); rl.addWidget(self.frames, 1)
        right.setMinimumWidth(220)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(scroll); split.addWidget(centre); split.addWidget(right)
        split.setStretchFactor(1, 1)
        lay = QVBoxLayout(self); lay.addWidget(self.header); lay.addWidget(split, 1)

        # ---- signals
        self.live_timer = QTimer(self); self.live_timer.setSingleShot(True); self.live_timer.setInterval(120)
        self.live_timer.timeout.connect(self._detect_live)
        self.saved.currentRowChanged.connect(self._saved_selected)
        self.use_saved.clicked.connect(self._use_saved)
        self.import_btn.clicked.connect(self._import)
        self.find.clicked.connect(self._find)
        self.sel_clean.clicked.connect(lambda: self._select(set(i for i, d in self.detections.items() if d.usable(self.spec()))))
        self.sel_none.clicked.connect(lambda: self._select(set()))
        self.calibrate.clicked.connect(self._calibrate)
        self.save.clicked.connect(self._save)
        self.method.currentIndexChanged.connect(self._update_recommendation)
        self.base.currentIndexChanged.connect(self._update_coverage)
        self.mode.currentIndexChanged.connect(self.show_frame)
        self.searched.toggled.connect(self.show_frame)
        self.use_frame.toggled.connect(self._toggle_current)
        self.bar.frameChanged.connect(self._goto)
        self.timeline.frameRequested.connect(lambda i: self.bar.set_frame(i, True))
        self.frames.currentItemChanged.connect(lambda item, _: item and self.bar.set_frame(item.data(Qt.UserRole), True))
        self.frames.itemChanged.connect(self._item_ticked)
        self.busy.cancelRequested.connect(lambda: self.task and self.task.cancel())
        for w in (self.sq_x, self.sq_y, self.sq_mm, self.grid_err):
            w.valueChanged.connect(self._spec_changed)
        state.recordingLoaded.connect(self.on_recording)
        state.calibrationsListChanged.connect(self.refresh_saved)
        state.calibrationChanged.connect(lambda _: self._mark_current())
        self.refresh_saved()

    # ------------------------------------------------------------------ saved calibrations
    def refresh_saved(self):
        files = self.state.calibration_files()
        self.saved.blockSignals(True); self.base.blockSignals(True)
        self.saved.clear(); self.base.clear()
        self.base.addItem('(none: plain detection)', None)
        for f in files:
            item = QListWidgetItem(f.stem); item.setData(Qt.UserRole, str(f))
            self.saved.addItem(item)
            self.base.addItem(f.stem, str(f))
        self.saved.blockSignals(False); self.base.blockSignals(False)
        if self.base.count() > 1:
            current = self.state.settings.value('calibration', '')
            k = self.base.findData(current)
            self.base.setCurrentIndex(k if k > 0 else 1)
        self._mark_current()

    def _mark_current(self):
        current = str(self.state.settings.value('calibration', ''))
        for k in range(self.saved.count()):
            item = self.saved.item(k)
            on = item.data(Qt.UserRole) == current and self.state.calibration is not None
            item.setText(Path(item.data(Qt.UserRole)).stem + ('   ✓ used for SLAM' if on else ''))
            if on and self.saved.currentRow() < 0:
                self.saved.setCurrentRow(k)

    def _saved_path(self) -> Path | None:
        item = self.saved.currentItem()
        return Path(item.data(Qt.UserRole)) if item else None

    def _saved_selected(self, _row):
        path = self._saved_path()
        if path is None:
            self.saved_info.setText('')
            return
        try:
            self.saved_info.setText(calibration_text(StereoCalibration.load(path), path))
        except (ValueError, KeyError, OSError) as error:
            self.saved_info.setText(f'cannot read: {error}')

    def _use_saved(self):
        path = self._saved_path()
        if path is not None:
            self.state.set_calibration(StereoCalibration.load(path), path)

    def _import(self):
        name, _ = QFileDialog.getOpenFileName(self, 'Import calibration (JSON, or stereo_calibration.json of a SLAM.v2 folder)',
                                              str(Path.home()), 'Calibration (*.json)')
        if not name:
            return
        try:
            cal = StereoCalibration.load(Path(name))
        except (ValueError, KeyError, OSError) as error:
            QMessageBox.warning(self, 'Import', f'Not a calibration: {error}')
            return
        target = self._free_path(cal.name or Path(name).stem)
        cal.name = target.stem
        cal.save(target)
        self.state.calibrationsListChanged.emit()

    @staticmethod
    def _free_path(name: str) -> Path:
        name = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in name) or 'calibration'
        path, k = CALIBRATIONS / f'{name}.json', 2
        while path.exists():
            path, k = CALIBRATIONS / f'{name}_{k}.json', k + 1
        return path

    # ------------------------------------------------------------------ board search
    def spec(self) -> BoardSpec:
        return BoardSpec(self.sq_x.value(), self.sq_y.value(), self.sq_mm.value() / 1000, 'black', self.grid_err.value())

    def base_calibration(self) -> StereoCalibration | None:
        path = self.base.currentData()
        return StereoCalibration.load(Path(path)) if path else None

    def on_recording(self, rec):
        self.detections, self.selected, self.live, self.result = {}, set(), None, None
        self.frames.clear(); self.report.setText(''); self.save.setEnabled(False)
        self.mode.setCurrentIndex(0); self.mode.model().item(1).setEnabled(False)
        if rec is None:
            self.bar.set_count(0); self.left.set_image(None); self.right.set_image(None)
            return
        self.bar.set_count(len(rec), rec.times_s())
        self.timeline.set_recording(rec)
        self.name.setText(f'{rec.name}_board')
        self._update_coverage()
        self.show_frame()

    def _spec_changed(self):
        self.live = None
        if self.detections:
            self._refresh_lists()
        self.show_frame()

    def _find(self):
        rec = self.state.recording
        if rec is None or self._busy():
            return
        frames = list(range(0, len(rec), self.step.value()))
        spec, base = self.spec(), self.base_calibration()
        self.task = Task(lambda progress, cancelled: detect_frames(rec, frames, spec, base, progress, cancelled), self)
        self.task.succeeded.connect(self._found)
        self._start(self.task, f'searching {len(frames)} frames')

    def _found(self, detections):
        spec = self.spec()
        self.detections = {d.index: d for d in detections}
        self.selected = {d.index for d in detections if d.usable(spec)}
        self._refresh_lists()
        self.show_frame()

    def _refresh_lists(self):
        spec = self.spec()
        self.frames.blockSignals(True)
        self.frames.clear()
        for i in sorted(self.detections):
            d = self.detections[i]
            label = d.label(spec)
            item = QListWidgetItem(f'{i:5d}   {label}')
            item.setData(Qt.UserRole, i)
            item.setForeground(QColor(*LABEL_COLOURS[label]))
            if d.left.found or d.right.found:
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if i in self.selected else Qt.Unchecked)
            self.frames.addItem(item)
        self.frames.blockSignals(False)
        found = [i for i in sorted(self.detections) if self.detections[i].left.found or self.detections[i].right.found]
        self.timeline.set_lane('Board', found, [LABEL_COLOURS[self.detections[i].label(spec)] for i in found])
        self.timeline.set_lane('Ticked', sorted(self.selected))
        usable = sum(d.usable(spec) for d in self.detections.values())
        self.frames_label.setText(f'{len(self.detections)} searched · {usable} clean in both · {len(self.selected)} ticked')
        self._update_coverage()

    def _select(self, frames: set):
        self.selected = set(frames)
        self._refresh_lists()
        self.show_frame()

    def _item_ticked(self, item):
        i = item.data(Qt.UserRole)
        (self.selected.add if item.checkState() == Qt.Checked else self.selected.discard)(i)
        self.timeline.set_lane('Ticked', sorted(self.selected))
        self._update_coverage()
        if i == self.bar.value():
            self.show_frame()

    def _toggle_current(self, on: bool):
        i = self.bar.value()
        if i not in self.detections and self.live is not None:
            self.detections[i] = self.live
        (self.selected.add if on else self.selected.discard)(i)
        self._refresh_lists()

    def chosen(self) -> list:
        return [self.detections[i] for i in sorted(self.selected) if i in self.detections]

    def _update_coverage(self):
        rec = self.state.recording
        chosen = self.chosen()
        spec = self.spec()
        if not chosen:
            self.coverage.setText('No frames ticked.' if self.detections else 'No frames searched yet.')
            self.heatmap.set_image(None)
            self._update_recommendation()
            return
        base = self.base_calibration()
        cov = coverage(chosen, spec, base)
        text = f"{cov['views']} usable views · {cov['image_coverage']:.0%} of the image covered"
        if cov.get('distance_m'):
            d = cov['distance_m']
            text += (f"<br>board at {d[0]:.2f}–{d[2]:.2f} m (×{cov['distance_ratio']:.2f}) · tilt up to {cov['max_tilt_deg']:.0f}°"
                     f"<br><span style='color:#889'>A lens calibration needs ≥15 views, distances ×1.4 and tilts ≥25°.</span>")
        self.coverage.setText(text)
        if rec is not None:
            heat = corner_heatmap(chosen, spec, rec.image_size)
            self.heatmap.set_image(cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO))
        self._update_recommendation()

    def _update_recommendation(self, *_):
        chosen = self.chosen()
        if not chosen:
            self.recommendation.setText('')
            return
        method, reason = recommend(chosen, self.spec(), self.base_calibration())
        name = dict(METHODS)[method].split(':')[0]
        self.recommendation.setText(f'Recommended: <b>{name}</b> — {reason}')

    # ------------------------------------------------------------------ frame display
    def _goto(self, i: int):
        self.timeline.set_frame(i)
        self.live = None
        self.show_frame()
        if i not in self.detections and self.mode.currentIndex() == 0:
            self.live_timer.start()

    def _detect_live(self):
        rec = self.state.recording
        if rec is None:
            return
        i = self.bar.value()
        self.live = detect_pair(i, *rec.pair(i), self.spec(), self.base_calibration())
        self.show_frame()

    def show_frame(self, *_):
        rec = self.state.recording
        if rec is None:
            return
        i = self.bar.value()
        left, right = rec.pair(i)
        if self.mode.currentIndex() == 1 and self.result is not None:
            l, r = Rectifier(self.result.calibration).pair(left, right) if not hasattr(self, '_new_rect') else self._new_rect.pair(left, right)
            self.left.set_image(epipolar_lines(l)); self.right.set_image(epipolar_lines(r))
            self.frame_status.setText('rectified with the new calibration: corners should sit on the same rows')
            return
        spec = self.spec()
        det = self.detections.get(i) or (self.live if self.live is not None and self.live.index == i else None)
        if det is None:
            self.left.set_image(left); self.right.set_image(right)
            self.frame_status.setText('searching…' if self.state.recording is not None else '')
            self.use_frame.setEnabled(False)
            return
        show = self.searched.isChecked()
        self.left.set_image(draw(left, det.left, spec, show)); self.right.set_image(draw(right, det.right, spec, show))
        self.frame_status.setText(f'frame {i}: {det.label(spec)}')
        self.use_frame.blockSignals(True)
        self.use_frame.setEnabled(det.left.found and det.right.found)
        self.use_frame.setChecked(i in self.selected)
        self.use_frame.blockSignals(False)

    # ------------------------------------------------------------------ calibrate / save
    def _calibrate(self):
        rec = self.state.recording
        chosen = self.chosen()
        if rec is None or self._busy():
            return
        spec, base = self.spec(), self.base_calibration()
        method = self.method.currentData()
        if method == 'auto':
            method = recommend(chosen, spec, base)[0]
        if method == 'keep_lens' and base is None:
            QMessageBox.warning(self, 'Calibrate', '"Keep lenses" needs a lens model: pick one under "Lens model".')
            return

        def work(progress, cancelled):
            if method == 'full':
                result = calibrate_full(chosen, spec, rec.image_size, base, progress=progress)
            else:
                result = calibrate_keep_lens(chosen, spec, base, rec, progress=progress)
            progress(.95, 'checking rectified rows')
            validate(result, rec)
            return result

        self.task = Task(work, self)
        self.task.succeeded.connect(self._calibrated)
        self._start(self.task, f'calibrating ({method}) from {len(chosen)} frames')

    def _calibrated(self, result):
        self.result = result
        self._new_rect = Rectifier(result.calibration)
        cal, rep = result.calibration, result.report
        cal.name = self.name.text().strip() or 'calibration'
        lines = [f"<b>Method:</b> {result.method} · {rep.get('views')} views",
                 calibration_text(cal).split('<br>', 1)[1]]
        if 'stereo_rms_px' in rep:
            lines.append(f"fit rms: left {rep['left_rms_px']:.2f} px, right {rep['right_rms_px']:.2f} px, stereo {rep['stereo_rms_px']:.2f} px")
        if rep.get('board_distance_m'):
            d = rep['board_distance_m']
            lines.append(f'board seen at {d[0]:.2f}–{d[2]:.2f} m')
        for w in result.warnings:
            lines.append(f"<span style='color:#fb5'>⚠ {w}</span>")
        self.report.setText('<br>'.join(lines))
        self.save.setEnabled(True)
        self.mode.model().item(1).setEnabled(True)
        self.mode.setCurrentIndex(1)

    def _save(self):
        if self.result is None:
            return
        cal = self.result.calibration
        path = self._free_path(self.name.text().strip() or 'calibration')
        cal.name = path.stem
        cal.metadata['source_recording'] = str(self.state.recording.path) if self.state.recording else ''
        cal.save(path)
        self.state.calibrationsListChanged.emit()
        self.state.set_calibration(cal, path)
        self.report.setText(self.report.text() + f"<br><span style='color:#7c9'>Saved to {path}</span>")
        self.save.setEnabled(False)

    # ------------------------------------------------------------------ helpers
    def _busy(self) -> bool:
        return self.task is not None and self.task.isRunning()

    def _start(self, task: Task, text: str):
        task.progress.connect(self.busy.update_progress)
        task.failed.connect(lambda msg: QMessageBox.warning(self, 'Calibration', msg))
        for s in (task.succeeded, task.failed, task.cancelled_):
            s.connect(self.busy.finish)
            s.connect(lambda *_: (self.find.setEnabled(True), self.calibrate.setEnabled(True)))
        self.find.setEnabled(False); self.calibrate.setEnabled(False)
        self.busy.start(text)
        task.start()
