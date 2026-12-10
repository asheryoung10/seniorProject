"""Step 4 - Results: SLAM runs saved in the selected recording's slamOutput folder, shown in 3D."""
from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from ...calibration import Rectifier
from ...slam import SlamRun, list_runs
from ...viewer.cloud_view import CloudView
from ..state import AppState
from ..widgets import BusyBar, ElidedLabel, FlowLayout, ImageView, StepHeader
from ..workers import Task
from .slam_tab import open_folder


FLY_HINT = 'Minecraft Fly: Drag = look around · W/A/S/D = move · Space/E = up · Shift/C/Q = down · Ctrl = sprint · Wheel = speed · F = Orbit'
ORBIT_HINT = 'Orbit: Left-drag = orbit · Right-drag = pan · Wheel = zoom · W/A/S/D/Space/Shift = move · F = Minecraft Fly'


class ResultsTab(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.run: SlamRun | None = None
        self.trajectory = None
        self.rectifier = None
        self.task = None

        self.header = StepHeader('4 · Results', 'Inspect saved runs in 3D with Minecraft-style fly or orbit navigation and pose camera alignment.')
        self.runs = QListWidget(); self.runs.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); self.runs.setWordWrap(True)
        self.info = QLabel(''); self.info.setWordWrap(True); self.info.setTextFormat(Qt.RichText)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.open = QPushButton('Open folder'); self.open.setEnabled(False)
        self.refresh = QPushButton('Refresh')
        self.max_points = QSpinBox(); self.max_points.setRange(100_000, 50_000_000); self.max_points.setSingleStep(500_000)
        self.max_points.setValue(4_000_000); self.max_points.setGroupSeparatorShown(True)
        self.max_points.setToolTip('Larger clouds are randomly thinned for display (the file is not changed).')
        self.busy = BusyBar()
        self.photo = ImageView('Load the recording to see the photo of the selected pose', (120, 80))

        top_left = QWidget(); tll = QVBoxLayout(top_left); tll.setContentsMargins(2, 2, 2, 2); tll.setSpacing(4)
        tll.addWidget(QLabel('Saved runs (newest first)')); tll.addWidget(self.runs, 1)
        row = QHBoxLayout(); row.setSpacing(4); row.addWidget(self.open); row.addWidget(self.refresh); tll.addLayout(row)
        row = QHBoxLayout(); row.setSpacing(4); row.addWidget(QLabel('Max pts')); row.addWidget(self.max_points, 1); tll.addLayout(row)
        tll.addWidget(self.busy)
        info_scroll = QScrollArea(); info_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        info_scroll.setWidgetResizable(True); info_scroll.setWidget(self.info)
        tll.addWidget(info_scroll, 1)

        left = QSplitter(Qt.Vertical)
        left.addWidget(top_left); left.addWidget(self.photo)
        left.setStretchFactor(0, 3); left.setStretchFactor(1, 2)
        left.setMinimumWidth(200)

        self.view = CloudView()
        self.nav_mode = QComboBox(); self.nav_mode.addItems(['Minecraft Fly', 'Orbit'])
        self.speed_label = QLabel(f'{self.view.fly_speed:.1f} m/s')
        self.speed_label.setToolTip('Fly speed (adjust with mouse wheel in Fly mode)')
        self.path = QCheckBox('Path'); self.path.setChecked(True)
        self.colour = QComboBox(); self.colour.addItems(['Photo grey', 'Height'])
        self.size = QSlider(Qt.Horizontal); self.size.setRange(1, 10); self.size.setValue(3); self.size.setFixedWidth(70)
        self.top = QPushButton('Top'); self.reset = QPushButton('Reset')
        self.camera = QCheckBox('Camera view')
        self.fly = QPushButton('Follow path'); self.fly.setCheckable(True)
        self.pose = QSlider(Qt.Horizontal); self.pose_label = ElidedLabel('–')
        bar_w = QWidget()
        bar = FlowLayout(bar_w, margin=0, h_spacing=6, v_spacing=4)
        for w in (self.nav_mode, self.speed_label, self.path, QLabel('Colour'), self.colour,
                  QLabel('Size'), self.size, self.top, self.reset, self.camera, self.fly):
            bar.addWidget(w)
        self.nav_hint = ElidedLabel(FLY_HINT)
        self.nav_hint.setObjectName('Path')
        pose_bar = QHBoxLayout(); pose_bar.setSpacing(6); pose_bar.addWidget(QLabel('Pose')); pose_bar.addWidget(self.pose, 2); pose_bar.addWidget(self.pose_label, 1)
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(4)
        right.setMinimumWidth(260)
        rl.addWidget(bar_w); rl.addWidget(self.view, 1); rl.addWidget(self.nav_hint); rl.addLayout(pose_bar)

        split = QSplitter(Qt.Horizontal); split.addWidget(left); split.addWidget(right); split.setStretchFactor(1, 1)
        split.setSizes([245, 680])
        lay = QVBoxLayout(self); lay.setContentsMargins(6, 6, 6, 6); lay.setSpacing(4)
        lay.addWidget(self.header); lay.addWidget(split, 1)

        self.timer = QTimer(self); self.timer.setInterval(40); self.timer.timeout.connect(self._fly_step)
        self.runs.currentRowChanged.connect(self._selected)
        self.refresh.clicked.connect(self.refresh_runs)
        self.open.clicked.connect(lambda: self.run and open_folder(self.run.path))
        self.max_points.editingFinished.connect(lambda: self.run and self._load_cloud())
        self.nav_mode.currentIndexChanged.connect(lambda i: self.view.set_fly_mode(i == 0))
        self.view.navModeChanged.connect(self._nav_mode_changed)
        self.view.flySpeedChanged.connect(lambda v: self.speed_label.setText(f'{v:.1f} m/s'))
        self.path.toggled.connect(lambda on: (setattr(self.view, 'show_path', on), self.view.update()))
        self.colour.currentIndexChanged.connect(lambda i: (setattr(self.view, 'colour_mode', i), self.view.update()))
        self.size.valueChanged.connect(lambda v: (setattr(self.view, 'point_size', float(v)), self.view.update()))
        self.top.clicked.connect(lambda: (self.camera.setChecked(False), self.view.view_top()))
        self.reset.clicked.connect(lambda: (self.camera.setChecked(False), self.view.reset_view()))
        self.camera.toggled.connect(self._camera_toggled)
        self.fly.toggled.connect(lambda on: self.timer.start() if on else self.timer.stop())
        self.pose.valueChanged.connect(self._pose_changed)
        self.busy.cancelRequested.connect(lambda: self.task and self.task.cancel())
        self.view.viewChanged.connect(lambda: self.camera.isChecked() and not self.view.camera_view and self.camera.setChecked(False))
        state.recordingSelected.connect(lambda _: self.refresh_runs())
        state.recordingLoaded.connect(lambda _: self._pose_changed(self.pose.value()))
        state.runsChanged.connect(self.refresh_runs)

    def _nav_mode_changed(self, fly_on: bool):
        self.nav_mode.blockSignals(True)
        self.nav_mode.setCurrentIndex(0 if fly_on else 1)
        self.nav_mode.blockSignals(False)
        self.speed_label.setVisible(fly_on)
        self.nav_hint.setText(FLY_HINT if fly_on else ORBIT_HINT)

    # ---------- runs ----------
    def refresh_runs(self, select_newest: bool = True):
        self.runs.blockSignals(True)
        self.runs.clear()
        source = self.state.source
        runs = list_runs(source.path) if source is not None else []
        for run in runs:
            item = QListWidgetItem(f'{run.name}\n   {run.summary()}')
            item.setData(Qt.UserRole, str(run.path))
            self.runs.addItem(item)
        self.runs.blockSignals(False)
        if runs and select_newest:
            self.runs.setCurrentRow(0)
        elif not runs:
            self.run = None
            self.info.setText('No SLAM runs yet for this recording.' if source else 'Select a recording.')
            self.view.clear(); self.open.setEnabled(False)

    def _selected(self, row: int):
        if row < 0:
            return
        from pathlib import Path
        self.run = SlamRun.load(Path(self.runs.item(row).data(Qt.UserRole)))
        self.open.setEnabled(True)
        self._show_info()
        try:
            cal = self.run.calibration()
            self.view.set_camera(cal.K_rect, cal.image_size)
            self.rectifier = Rectifier(cal)
        except (OSError, ValueError, KeyError):
            self.rectifier = None
        traj = self.run.trajectory()
        self.trajectory = traj.piece(0)
        index = {int(f): k for k, f in enumerate(self.trajectory.frames)}
        loops = [(index[a], index[b]) for a, b in self.run.loops() if a in index and b in index]
        self.view.clear()
        if len(self.trajectory):
            self.view.set_trajectory(self.trajectory.poses, self.trajectory.frames, loops)
        self.pose.blockSignals(True); self.pose.setRange(0, max(len(self.trajectory) - 1, 0)); self.pose.setValue(0); self.pose.blockSignals(False)
        self._pose_changed(0)
        self._load_cloud()

    def _show_info(self):
        i = self.run.info
        st = i.get('stages', {})
        lines = [f'<b>{self.run.name}</b>', self.run.summary(),
                 f"calibration <b>{i.get('calibration', '?')}</b> · frames {i.get('frame_range', ['?', '?'])[0]}–{i.get('frame_range', ['?', '?'])[1]}"]
        if 'odometry' in st:
            o = st['odometry']
            lines.append(f"odometry: {o['posed_frames']} posed, {o['segments']} segment(s), median {o['median_inliers']:.0f} inliers")
        if 'loops' in st:
            lp = st['loops']
            lines.append(f"loops: {lp['loops']} found, {lp.get('loops_kept', '?')} kept, {lp.get('relocalized', 0)} relocalised; "
                         f"map pieces {lp.get('map_pieces', [])[:6]}")
        if 'dense' in st:
            lines.append(f"dense: {st['dense'].get('points', 0):,} points from {st['dense'].get('frames', '?')} frames")
        lines.append('Only map piece 0 (the largest connected part) is shown and has a point cloud.')
        lines.append(f"<span style='color:#889'>{self.run.path}</span>")
        self.info.setText('<br>'.join(lines))
        self.info.setToolTip(json.dumps(i.get('config', {}), indent=1)[:3000])

    def _load_cloud(self):
        run, limit = self.run, self.max_points.value()
        if run is None or run.cloud_file is None:
            return
        if self.task is not None and self.task.isRunning():
            self.task.cancel()
        self.task = Task(lambda progress, cancelled: (run, run.cloud(limit)), self)
        self.task.succeeded.connect(self._cloud_loaded)
        self.task.succeeded.connect(self.busy.finish); self.task.failed.connect(self.busy.finish)
        self.busy.start(f'reading {run.cloud_file.name} ({run.cloud_file.stat().st_size / 2 ** 20:.0f} MB)')
        self.busy.cancel.setEnabled(False)
        self.task.start()

    def _cloud_loaded(self, result):
        run, cloud = result
        if run is not self.run or cloud is None:
            return
        self.view.set_cloud(*cloud)

    # ---------- pose / camera ----------
    def _pose_changed(self, k: int):
        if self.trajectory is None or not len(self.trajectory):
            self.pose_label.setText('–')
            return
        self.view.set_current(k)
        f = int(self.trajectory.frames[k])
        self.pose_label.setText(f'frame {f} · {self.trajectory.times_s[k]:.2f} s · {self.trajectory.states[k]}')
        rec = self.state.recording
        if rec is not None and self.run is not None and str(rec.path) == self.run.info.get('recording') and f < len(rec):
            left_img = rec.pair(f)[0]
            img = left_img if self.rectifier is None else self.rectifier.left(left_img)
            self.photo.set_image(img)
        else:
            self.photo.set_image(None)

    def _camera_toggled(self, on: bool):
        self.view.camera_view = on
        if on:
            self.view.setFocus()
        self.view.update()

    def _fly_step(self):
        if self.trajectory is None or not len(self.trajectory):
            self.fly.setChecked(False)
            return
        k = self.pose.value() + 2
        if k >= len(self.trajectory):
            self.fly.setChecked(False)
            return
        self.pose.setValue(k)
        if not self.camera.isChecked():
            self.view.follow(k)
