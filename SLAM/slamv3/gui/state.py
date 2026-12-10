"""Application state shared by all tabs: the recordings folder, the loaded recording, the calibration and the settings.

Tabs read from this object and listen to its signals instead of talking to each other. Only one recording is held in
memory at a time (a 100 s recording is about 1.5 GB).
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Signal

from ..calibration import Rectifier, StereoCalibration
from ..config import PipelineConfig
from ..data import RecordingSource, StereoRecording, discover

PACKAGE_ROOT = Path(__file__).resolve().parents[2]          # SLAMV3/
CALIBRATIONS = PACKAGE_ROOT / 'calibrations'


class AppState(QObject):
    sourcesChanged = Signal()
    recordingSelected = Signal(object)        # RecordingSource (before loading)
    recordingLoaded = Signal(object)          # StereoRecording, or None when cleared
    calibrationChanged = Signal(object)       # StereoCalibration or None
    calibrationsListChanged = Signal()
    configChanged = Signal()
    runsChanged = Signal()                    # a SLAM run was added for the loaded recording

    def __init__(self, root: Path | None = None):
        super().__init__()
        self.settings = QSettings('capstone', 'slamv3')
        self.root = Path(root or self.settings.value('recordings_root', str(Path.home() / 'Downloads'))).expanduser()
        self.sources: list[RecordingSource] = []
        self.source: RecordingSource | None = None
        self.recording: StereoRecording | None = None
        self.calibration: StereoCalibration | None = None
        self._rectifier: Rectifier | None = None
        self.config = PipelineConfig()
        CALIBRATIONS.mkdir(exist_ok=True)

    # ---------- recordings ----------
    def set_root(self, root: Path):
        self.root = Path(root)
        self.settings.setValue('recordings_root', str(self.root))
        self.refresh_sources()

    def refresh_sources(self):
        self.sources = discover(self.root)
        self.sourcesChanged.emit()

    def select_source(self, source: RecordingSource):
        self.source = source
        self.settings.setValue('last_recording', str(source.path))
        if self.recording is not None and self.recording.path != source.path:
            self.recording = None                  # free the previous one before loading the next
            self.recordingLoaded.emit(None)
        self.recordingSelected.emit(source)

    def set_recording(self, recording: StereoRecording):
        self.recording = recording
        self.recordingLoaded.emit(recording)

    # ---------- calibrations ----------
    def calibration_files(self) -> list[Path]:
        return sorted(CALIBRATIONS.glob('*.json'))

    def set_calibration(self, calibration: StereoCalibration | None, path: Path | None = None):
        self.calibration = calibration
        self._rectifier = None
        if path is not None:
            self.settings.setValue('calibration', str(path))
        self.calibrationChanged.emit(calibration)

    def load_saved_calibration(self):
        saved = self.settings.value('calibration', '')
        candidates = ([Path(saved)] if saved else []) + self.calibration_files()
        for path in candidates:
            if path.is_file():
                try:
                    self.set_calibration(StereoCalibration.load(path), path)
                    return
                except (ValueError, KeyError):
                    continue

    def rectifier(self) -> Rectifier | None:
        if self.calibration is None:
            return None
        if self._rectifier is None:
            self._rectifier = Rectifier(self.calibration)
        return self._rectifier
