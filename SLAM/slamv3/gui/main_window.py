"""Main window: recordings folder and calibration in the toolbar, recordings on the left, one tab per workflow step."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDockWidget, QFileDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QProgressBar, QPushButton, QSizePolicy, QTabWidget, QToolBar, QVBoxLayout, QWidget)

from ..calibration import StereoCalibration
from ..data import load
from .state import AppState
from .tabs.calibration_tab import CalibrationTab
from .tabs.features_tab import FeaturesTab
from .tabs.preview_tab import PreviewTab
from .tabs.results_tab import ResultsTab
from .tabs.slam_tab import SlamTab
from .workers import Task

LAYOUTS = {'raw_new': 'stereo.bin', 'raw_old': 'stereo.bin (old recorder)', 'export': 'PNG export'}


class MainWindow(QMainWindow):
    def __init__(self, state: AppState | None = None):
        super().__init__()
        self.state = state or AppState()
        self.loader: Task | None = None
        self.setWindowTitle('SLAMV3 · stereo SLAM workbench')

        # ---- toolbar
        tb = QToolBar('Main'); tb.setMovable(False); self.addToolBar(tb)
        self.root_label = QLabel(); self.root_label.setObjectName('Path')
        choose = QPushButton('Recordings folder…'); choose.clicked.connect(self._choose_root)
        refresh = QPushButton('Rescan'); refresh.clicked.connect(self.state.refresh_sources)
        self.cal_combo = QComboBox(); self.cal_combo.setMinimumWidth(240)
        self.cal_combo.setToolTip('Calibration used for rectification, feature tests and SLAM (manage them in step 2).')
        tb.addWidget(choose); tb.addWidget(refresh); tb.addWidget(self.root_label)
        spacer = QWidget(); spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        tb.addWidget(QLabel('Calibration  ')); tb.addWidget(self.cal_combo)

        # ---- recordings dock
        self.list = QListWidget(); self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); self.list.setWordWrap(True)
        self.rec_info = QLabel(''); self.rec_info.setWordWrap(True)
        dock_body = QWidget(); dl = QVBoxLayout(dock_body); dl.setContentsMargins(4, 4, 4, 4)
        dl.addWidget(self.list, 1); dl.addWidget(self.rec_info)
        dock = QDockWidget('Recordings'); dock.setWidget(dock_body); dock.setFeatures(QDockWidget.DockWidgetMovable)
        dock.setMinimumWidth(260)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

        # ---- tabs
        self.preview = PreviewTab(self.state)
        self.calibration = CalibrationTab(self.state)
        self.features = FeaturesTab(self.state)
        self.slam = SlamTab(self.state)
        self.results = ResultsTab(self.state)
        self.tabs = QTabWidget()
        for tab, name in ((self.preview, '1 · Recording'), (self.calibration, '2 · Calibration'), (self.features, '3 · Features'),
                          (self.slam, '4 · Run SLAM'), (self.results, '5 · Results')):
            self.tabs.addTab(tab, name)
        self.setCentralWidget(self.tabs)
        self.slam.show_result.clicked.connect(lambda: self.tabs.setCurrentWidget(self.results))

        # ---- status bar
        self.load_bar = QProgressBar(); self.load_bar.setRange(0, 1000); self.load_bar.setFixedWidth(220); self.load_bar.hide()
        self.status = QLabel('')
        self.statusBar().addWidget(self.status, 1); self.statusBar().addPermanentWidget(self.load_bar)

        # ---- signals
        self.list.currentRowChanged.connect(self._recording_clicked)
        self.cal_combo.currentIndexChanged.connect(self._calibration_picked)
        self.state.sourcesChanged.connect(self._fill_list)
        self.state.calibrationsListChanged.connect(self._fill_calibrations)
        self.state.calibrationChanged.connect(lambda _: self._fill_calibrations())
        self.state.recordingLoaded.connect(self._loaded)

        self.state.load_saved_calibration()
        self._fill_calibrations()
        self._show_root()
        self.state.refresh_sources()
        self.resize(1500, 950)

    # ---------- recordings ----------
    def _show_root(self):
        self.root_label.setText(f'  {self.state.root}')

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
            item = QListWidgetItem(f'{s.name}\n   {s.pairs} pairs · {s.duration_s:.0f} s' + (f' · {runs} run(s)' if runs else ''))
            item.setData(Qt.UserRole, k)
            item.setToolTip(f'{s.path}\n{LAYOUTS.get(s.layout, s.layout)} · about {s.size_bytes / 2 ** 20:.0f} MB in memory'
                            + (' · IMU' if s.has_imu else ''))
            self.list.addItem(item)
            if str(s.path) == last:
                select = k
        self.list.blockSignals(False)
        self.status.setText(f'{len(self.state.sources)} recordings in {self.state.root}')
        if select >= 0:
            self.list.setCurrentRow(select)

    def _recording_clicked(self, row: int):
        if row < 0:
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
        self.rec_info.setText(f'{source.path}\n{LAYOUTS.get(source.layout, source.layout)}')
        self.loader = Task(lambda progress, cancelled: load(source, progress, cancelled), self)
        self.loader.progress.connect(lambda f, t: (self.load_bar.setValue(int(1000 * f)), self.status.setText(f'Loading {source.name}: {t}')))
        self.loader.succeeded.connect(self.state.set_recording)
        self.loader.failed.connect(lambda msg: (self.load_bar.hide(), QMessageBox.warning(self, 'Load', msg)))
        self.loader.cancelled_.connect(self.load_bar.hide)
        self.load_bar.setValue(0); self.load_bar.show()
        self.status.setText(f'Loading {source.name} into memory…')
        self.loader.start()

    def _loaded(self, rec):
        self.load_bar.hide()
        if rec is not None:
            self.status.setText(f'{rec.name}: {len(rec)} pairs in memory ({(rec.left.nbytes + rec.right.nbytes) / 2 ** 20:.0f} MB)'
                                + (' · ' + ' · '.join(rec.notes) if rec.notes else ''))

    # ---------- calibration ----------
    def _fill_calibrations(self):
        current = str(self.state.settings.value('calibration', '')) if self.state.calibration is not None else ''
        self.cal_combo.blockSignals(True)
        self.cal_combo.clear()
        self.cal_combo.addItem('(none)', '')
        for f in self.state.calibration_files():
            self.cal_combo.addItem(f.stem, str(f))
        k = self.cal_combo.findData(current)
        self.cal_combo.setCurrentIndex(max(k, 0))
        self.cal_combo.blockSignals(False)

    def _calibration_picked(self, _):
        path = self.cal_combo.currentData()
        if not path:
            self.state.set_calibration(None)
            return
        try:
            self.state.set_calibration(StereoCalibration.load(Path(path)), Path(path))
        except (ValueError, KeyError, OSError) as error:
            QMessageBox.warning(self, 'Calibration', f'Cannot read {path}: {error}')

    def closeEvent(self, e):
        if self.slam.is_running():
            self.slam.cancel(); self.slam.worker.wait(5000)
        for t in (self.loader,):
            if t is not None and t.isRunning():
                t.cancel(); t.wait(3000)
        super().closeEvent(e)
