"""Main window: collapsible calibration + recording selector sidebar, slim toolbar, and 4 responsive workflow tabs."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSplitter, QTabWidget,
                               QToolBar, QVBoxLayout, QWidget)

from ..calibration import StereoCalibration
from ..data import load
from .state import AppState
from .tabs.features_tab import FeaturesTab
from .tabs.preview_tab import PreviewTab
from .tabs.results_tab import ResultsTab
from .tabs.slam_tab import SlamTab
from .widgets import ElidedLabel
from .workers import Task

LAYOUTS = {'raw_new': 'stereo.bin', 'raw_old': 'stereo.bin (old recorder)', 'export': 'PNG export'}


class MainWindow(QMainWindow):
    def __init__(self, state: AppState | None = None):
        super().__init__()
        self.state = state or AppState()
        self.loader: Task | None = None
        self.setWindowTitle('SLAMV3 · stereo SLAM workbench')

        # ---- slim toolbar
        tb = QToolBar('Main'); tb.setMovable(False); self.addToolBar(tb)
        self.sidebar_btn = QPushButton('Sidebar'); self.sidebar_btn.setCheckable(True); self.sidebar_btn.setChecked(True)
        self.sidebar_btn.setToolTip('Show or hide the Calibration & Recording sidebar')
        choose_cal = QPushButton('Calibrations…'); choose_cal.clicked.connect(self._choose_calibrations_root)
        choose_rec = QPushButton('Recordings…'); choose_rec.clicked.connect(self._choose_root)
        rescan = QPushButton('Rescan'); rescan.clicked.connect(self._rescan_all)
        self.cal_combo = QComboBox()
        self.cal_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cal_combo.setMinimumContentsLength(18)
        self.cal_combo.setToolTip('Calibration selected from the calibrations folder')
        self.active_summary = ElidedLabel('')
        self.active_summary.setObjectName('Path')
        tb.addWidget(self.sidebar_btn)
        tb.addSeparator()
        tb.addWidget(QLabel(' Cal: '))
        tb.addWidget(self.cal_combo)
        tb.addWidget(choose_cal)
        tb.addWidget(choose_rec)
        tb.addWidget(rescan)
        tb.addSeparator()
        tb.addWidget(self.active_summary)

        # ---- left sidebar (Calibration selector + Recording selector)
        cal_box = QGroupBox('Calibrations')
        cbl = QVBoxLayout(cal_box); cbl.setContentsMargins(6, 6, 6, 6); cbl.setSpacing(4)
        cal_top = QHBoxLayout(); cal_top.setSpacing(4)
        self.cal_root_label = ElidedLabel(''); self.cal_root_label.setObjectName('Path')
        cal_browse = QPushButton('…'); cal_browse.setFixedWidth(28); cal_browse.setToolTip('Choose calibrations folder')
        cal_browse.clicked.connect(self._choose_calibrations_root)
        cal_top.addWidget(self.cal_root_label, 1); cal_top.addWidget(cal_browse)
        self.cal_list = QListWidget()
        self.cal_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.cal_list.setWordWrap(True)
        self.cal_info = QLabel('Select a calibration.')
        self.cal_info.setWordWrap(True)
        self.cal_info.setTextFormat(Qt.RichText)
        self.cal_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        cbl.addLayout(cal_top); cbl.addWidget(self.cal_list, 1); cbl.addWidget(self.cal_info)

        rec_box = QGroupBox('Recordings')
        rbl = QVBoxLayout(rec_box); rbl.setContentsMargins(6, 6, 6, 6); rbl.setSpacing(4)
        rec_top = QHBoxLayout(); rec_top.setSpacing(4)
        self.root_label = ElidedLabel(''); self.root_label.setObjectName('Path')
        rec_browse = QPushButton('…'); rec_browse.setFixedWidth(28); rec_browse.setToolTip('Choose recordings folder')
        rec_browse.clicked.connect(self._choose_root)
        rec_top.addWidget(self.root_label, 1); rec_top.addWidget(rec_browse)
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setWordWrap(True)
        self.rec_info = ElidedLabel('')
        self.rec_info.setObjectName('Path')
        rbl.addLayout(rec_top); rbl.addWidget(self.list, 1); rbl.addWidget(self.rec_info)

        self.sidebar = QSplitter(Qt.Vertical)
        self.sidebar.setMinimumWidth(190)
        self.sidebar.addWidget(cal_box)
        self.sidebar.addWidget(rec_box)
        self.sidebar.setStretchFactor(0, 2)
        self.sidebar.setStretchFactor(1, 3)

        # ---- tabs (4 steps, no built-in calibration tooling)
        self.preview = PreviewTab(self.state)
        self.features = FeaturesTab(self.state)
        self.slam = SlamTab(self.state)
        self.results = ResultsTab(self.state)
        self.tabs = QTabWidget()
        for tab, name in ((self.preview, '1 · Recording'), (self.features, '2 · Features'),
                          (self.slam, '3 · Run SLAM'), (self.results, '4 · Results')):
            self.tabs.addTab(tab, name)
        self.slam.show_result.clicked.connect(lambda: self.tabs.setCurrentWidget(self.results))

        self.main_split = QSplitter(Qt.Horizontal)
        self.main_split.addWidget(self.sidebar)
        self.main_split.addWidget(self.tabs)
        self.main_split.setStretchFactor(0, 0)
        self.main_split.setStretchFactor(1, 1)
        self.main_split.setCollapsible(0, True)
        self.main_split.setCollapsible(1, False)
        self.main_split.setSizes([245, 960])
        self.setCentralWidget(self.main_split)

        # ---- status bar
        self.load_bar = QProgressBar(); self.load_bar.setRange(0, 1000); self.load_bar.setFixedWidth(180); self.load_bar.hide()
        self.status = ElidedLabel('')
        self.statusBar().addWidget(self.status, 1); self.statusBar().addPermanentWidget(self.load_bar)

        # ---- signals
        self.sidebar_btn.toggled.connect(self._toggle_sidebar)
        self.list.currentRowChanged.connect(self._recording_clicked)
        self.cal_list.currentRowChanged.connect(self._calibration_list_picked)
        self.cal_combo.currentIndexChanged.connect(self._calibration_combo_picked)
        self.state.sourcesChanged.connect(self._fill_list)
        self.state.calibrationsListChanged.connect(self._fill_calibrations)
        self.state.calibrationChanged.connect(self._calibration_updated)
        self.state.recordingLoaded.connect(self._loaded)

        self._show_calibrations_root()
        self._show_root()
        self.state.load_saved_calibration()
        self._fill_calibrations()
        self.state.refresh_sources()
        self._fit_screen()

    def _fit_screen(self):
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(1260, max(860, int(avail.width() * 0.92)))
            h = min(780, max(560, int(avail.height() * 0.90)))
            self.resize(min(w, avail.width()), min(h, avail.height()))
        else:
            self.resize(1160, 720)

    def _toggle_sidebar(self, visible: bool):
        self.sidebar.setVisible(visible)

    def _rescan_all(self):
        self.state.refresh_calibrations()
        self.state.refresh_sources()

    # ---------- recordings ----------
    def _show_root(self):
        self.root_label.setText(str(self.state.root))

    def _choose_root(self):
        folder = QFileDialog.getExistingDirectory(self, 'Folder that contains recordings', str(self.state.root))
        if folder:
            self.state.set_root(Path(folder))
            self._show_root()

    def _fill_list(self):
        last = str(self.state.settings.value('last_recording', ''))
        self.list.blockSignals(True)
        self.list.clear()
        select = -1
        for k, s in enumerate(self.state.sources):
            runs = len(s.runs())
            item = QListWidgetItem(f'{s.name}\n  {s.pairs} pairs · {s.duration_s:.0f} s'
                                   + (' · IMU' if s.has_imu else '')
                                   + (f' · {runs} run(s)' if runs else ''))
            item.setData(Qt.UserRole, k)
            item.setToolTip(f'{s.path}\n{LAYOUTS.get(s.layout, s.layout)} · ~{s.size_bytes / 2 ** 20:.0f} MB'
                            + (' · IMU' if s.has_imu else ''))
            self.list.addItem(item)
            if str(s.path) == last:
                select = k
        self.list.blockSignals(False)
        self.status.setText(f'{len(self.state.sources)} recordings in {self.state.root}')
        if select >= 0:
            self.list.setCurrentRow(select)

    def _recording_clicked(self, row: int):
        if row < 0 or row >= len(self.state.sources):
            return
        source = self.state.sources[row]
        if self.slam.is_running():
            QMessageBox.information(self, 'Recording', 'Stop the SLAM run before switching recordings.')
            return
        if self.state.recording is not None and self.state.recording.path == source.path:
            return
        if self.loader is not None and self.loader.isRunning():
            self.loader.cancel(); self.loader.wait()
        self.state.select_source(source)
        self.rec_info.setText(f'{source.name} · {LAYOUTS.get(source.layout, source.layout)}')
        self.loader = Task(lambda progress, cancelled: load(source, progress, cancelled), self)
        self.loader.progress.connect(lambda f, t: (self.load_bar.setValue(int(1000 * f)), self.status.setText(f'Loading {source.name}: {t}')))
        self.loader.succeeded.connect(self.state.set_recording)
        self.loader.failed.connect(lambda msg: (self.load_bar.hide(), QMessageBox.warning(self, 'Load', msg)))
        self.loader.cancelled_.connect(self.load_bar.hide)
        self.load_bar.setValue(0); self.load_bar.show()
        self.status.setText(f'Loading {source.name}…')
        self.loader.start()

    def _loaded(self, rec):
        self.load_bar.hide()
        if rec is not None:
            self.status.setText(f'{rec.name}: {len(rec)} pairs ({(rec.left.nbytes + rec.right.nbytes) / 2 ** 20:.0f} MB)'
                                + (' · ' + ' · '.join(rec.notes) if rec.notes else ''))
        self._update_calibration_info()
        self._update_active_summary()

    # ---------- calibrations ----------
    def _show_calibrations_root(self):
        self.cal_root_label.setText(str(self.state.calibrations_root))

    def _choose_calibrations_root(self):
        folder = QFileDialog.getExistingDirectory(self, 'Folder that contains calibrations', str(self.state.calibrations_root))
        if folder:
            self.state.set_calibrations_root(Path(folder))
            self._show_calibrations_root()

    def _fill_calibrations(self):
        current = str(self.state.calibration_path or '') if self.state.calibration is not None else ''
        self.cal_combo.blockSignals(True)
        self.cal_list.blockSignals(True)
        self.cal_combo.clear()
        self.cal_list.clear()
        self.cal_combo.addItem('(none)', '')
        selected_row = -1
        for k, src in enumerate(self.state.calibrations):
            self.cal_combo.addItem(src.name, str(src.path))
            meta_parts = []
            if src.image_size:
                meta_parts.append(f'{src.image_size[0]}×{src.image_size[1]}')
            if src.baseline_m is not None:
                meta_parts.append(f'{src.baseline_m * 100:.1f} cm')
            if src.rms_px is not None:
                meta_parts.append(f'RMS {src.rms_px:.2f}px')
            item = QListWidgetItem(f'{src.name}\n  ' + ' · '.join(meta_parts) if meta_parts else src.name)
            item.setData(Qt.UserRole, str(src.path))
            item.setToolTip(str(src.path))
            self.cal_list.addItem(item)
            if str(src.path) == current:
                selected_row = k
        idx = self.cal_combo.findData(current)
        self.cal_combo.setCurrentIndex(max(idx, 0))
        if selected_row >= 0:
            self.cal_list.setCurrentRow(selected_row)
        self.cal_combo.blockSignals(False)
        self.cal_list.blockSignals(False)
        self._update_calibration_info()
        self._update_active_summary()

    def _select_calibration_path(self, path_str: str):
        if not path_str:
            self.state.set_calibration(None)
            return
        try:
            self.state.set_calibration(StereoCalibration.load(Path(path_str)), Path(path_str))
        except (ValueError, KeyError, OSError) as error:
            QMessageBox.warning(self, 'Calibration', f'Cannot read {path_str}: {error}')

    def _calibration_combo_picked(self, _):
        self._select_calibration_path(self.cal_combo.currentData() or '')

    def _calibration_list_picked(self, row: int):
        if row < 0:
            return
        item = self.cal_list.item(row)
        if item is not None:
            self._select_calibration_path(item.data(Qt.UserRole) or '')

    def _calibration_updated(self, _):
        self._fill_calibrations()

    def _update_calibration_info(self):
        cal = self.state.calibration
        if cal is None:
            self.cal_info.setText('No calibration selected.')
            return
        s = cal.summary()
        parts = [f"<b>{cal.name}</b>",
                 f"{cal.image_size[0]}×{cal.image_size[1]} · baseline {s['baseline_cm']} cm · f {s['rectified_f']} px"]
        extras = []
        if s.get('camera_indices'):
            extras.append(f"cams {s['camera_indices']}")
        if s.get('rms_px') is not None:
            extras.append(f"RMS {s['rms_px']:.2f} px")
        if extras:
            parts.append(' · '.join(extras))
        rec = self.state.recording
        if rec is not None:
            if tuple(cal.image_size) != rec.image_size:
                parts.append(f"<span style='color:#f66'>Size mismatch ({rec.image_size[0]}×{rec.image_size[1]})</span>")
            elif cal.camera_indices and rec.camera_indices and cal.camera_indices != rec.camera_indices:
                parts.append(f"<span style='color:#fb5'>Camera order {cal.camera_indices} ≠ {rec.camera_indices}</span>")
        self.cal_info.setText('<br>'.join(parts))

    def _update_active_summary(self):
        rec = self.state.recording.name if self.state.recording else (self.state.source.name if self.state.source else 'none')
        cal = self.state.calibration.name if self.state.calibration else 'none'
        self.active_summary.setText(f'Rec: {rec}  |  Cal: {cal}')

    def closeEvent(self, e):
        if self.slam.is_running():
            self.slam.cancel(); self.slam.worker.wait(5000)
        for t in (self.loader,):
            if t is not None and t.isRunning():
                t.cancel(); t.wait(3000)
        super().closeEvent(e)
