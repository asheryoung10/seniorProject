"""Application state shared by all tabs: recordings folder, calibrations folder, loaded recording, calibration and settings.

Tabs read from this object and listen to its signals instead of talking to each other. Only one recording is held in
memory (or memmapped) at a time.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Signal

from ..calibration import CalibrationSource, Rectifier, StereoCalibration, discover_calibrations
from ..config import PipelineConfig
from ..data import RecordingSource, StereoRecording, discover

PACKAGE_ROOT = Path(__file__).resolve().parents[2]          # seniorProject/SLAM


def _default_folder(name: str, fallback: Path) -> Path:
    here = Path(__file__).resolve()
    for parent in list(here.parents) + [Path.cwd()]:
        candidate = parent / name
        if candidate.is_dir():
            return candidate
    return fallback


DEFAULT_RECORDINGS = _default_folder('recordings', Path.home() / 'Downloads')
DEFAULT_CALIBRATIONS = _default_folder('calibrations', PACKAGE_ROOT / 'calibrations')


class AppState(QObject):
    sourcesChanged = Signal()
    recordingSelected = Signal(object)        # RecordingSource (before loading)
    recordingLoaded = Signal(object)          # StereoRecording, or None when cleared
    calibrationChanged = Signal(object)       # StereoCalibration or None
    calibrationsListChanged = Signal()
    configChanged = Signal()
    runsChanged = Signal()                    # a SLAM run was added for the loaded recording

    def __init__(self, root: Path | None = None, calibrations_root: Path | None = None):
        super().__init__()
        self.settings = QSettings('capstone', 'slamv3')
        saved_rec = self.settings.value('recordings_dir', '')
        saved_cal = self.settings.value('calibrations_dir', '')
        self.root = Path(root or (saved_rec if saved_rec and Path(saved_rec).is_dir() else DEFAULT_RECORDINGS)).expanduser()
        self.calibrations_root = Path(
            calibrations_root or (saved_cal if saved_cal and Path(saved_cal).is_dir() else DEFAULT_CALIBRATIONS)
        ).expanduser()
        self.sources: list[RecordingSource] = []
        self.source: RecordingSource | None = None
        self.recording: StereoRecording | None = None
        self.calibrations: list[CalibrationSource] = []
        self.calibration: StereoCalibration | None = None
        self.calibration_path: Path | None = None
        self._rectifier: Rectifier | None = None
        self.config = PipelineConfig()

    # ---------- recordings ----------
    def set_root(self, root: Path):
        self.root = Path(root).expanduser()
        self.settings.setValue('recordings_dir', str(self.root))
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
    def set_calibrations_root(self, root: Path):
        self.calibrations_root = Path(root).expanduser()
        self.settings.setValue('calibrations_dir', str(self.calibrations_root))
        self.refresh_calibrations()

    def refresh_calibrations(self):
        self.calibrations = discover_calibrations(self.calibrations_root)
        self.calibrationsListChanged.emit()

    def calibration_files(self) -> list[Path]:
        return [c.path for c in self.calibrations]

    def set_calibration(self, calibration: StereoCalibration | None, path: Path | None = None):
        self.calibration = calibration
        self.calibration_path = Path(path) if path is not None else None
        self._rectifier = None
        if calibration is None:
            self.settings.setValue('calibration_path', '')
        elif path is not None:
            self.settings.setValue('calibration_path', str(path))
        self.calibrationChanged.emit(calibration)

    def load_saved_calibration(self):
        self.calibrations = discover_calibrations(self.calibrations_root)
        saved = str(self.settings.value('calibration_path', '') or '')
        candidates = ([Path(saved)] if saved else []) + [c.path for c in self.calibrations]
        for path in candidates:
            if path.exists():
                try:
                    self.set_calibration(StereoCalibration.load(path), path)
                    return
                except (ValueError, KeyError, OSError):
                    continue
        self.calibrationsListChanged.emit()

    def rectifier(self) -> Rectifier | None:
        if self.calibration is None:
            return None
        if self._rectifier is None:
            self._rectifier = Rectifier(self.calibration)
        return self._rectifier
