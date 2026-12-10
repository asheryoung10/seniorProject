"""Start the SLAMV3 desktop app:  python3 -m slamv3.gui  (or python3 run_gui.py)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from ..viewer.cloud_view import default_format

STYLE = """
QWidget { background: #1b1d22; color: #d8dae0; font-size: 12px; }
QGroupBox { border: 1px solid #33363e; border-radius: 6px; margin-top: 10px; padding: 4px; padding-top: 8px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #9fb4d8; }
QPushButton { background: #2b2f38; border: 1px solid #3c414c; border-radius: 4px; padding: 4px 8px; }
QPushButton:hover { background: #343944; }
QPushButton:checked { background: #3a5a8c; border-color: #4f79b8; }
QPushButton:disabled { color: #666a73; background: #23262c; }
QPushButton#Primary { background: #2f6fd0; border-color: #3b7fe0; color: white; font-weight: bold; }
QPushButton#Primary:disabled { background: #2a3a55; color: #8892a6; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: #23262d; border: 1px solid #3a3e48; border-radius: 4px; padding: 2px 4px; }
QListWidget, QTreeWidget, QTableWidget { background: #202329; border: 1px solid #33363e; border-radius: 4px; }
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected { background: #2f4f80; }
QTabBar::tab { background: #23262d; padding: 5px 12px; border-top-left-radius: 5px; border-top-right-radius: 5px; margin-right: 2px; }
QTabBar::tab:selected { background: #2f6fd0; color: white; font-weight: bold; }
QTabWidget::pane { border: 1px solid #33363e; }
QHeaderView::section { background: #262931; border: none; padding: 3px; }
QProgressBar { background: #23262d; border: 1px solid #3a3e48; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: #2f6fd0; border-radius: 3px; }
QFrame#StepHeader { background: #222a38; border-radius: 5px; }
QLabel#StepTitle { font-size: 13px; font-weight: bold; color: #e8ecf4; background: transparent; }
QLabel#StepText { color: #aab3c5; background: transparent; }
QLabel#Path { color: #9aa3b5; font-size: 11px; }
QToolBox::tab { background: #262a32; border-radius: 4px; padding: 4px; }
QSplitter::handle { background: #2c303a; }
QSplitter::handle:hover { background: #4a6fa5; }
QScrollArea { border: none; }
QToolTip { background: #2b2f38; color: #e0e0e0; border: 1px solid #4a4f5a; }
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='SLAMV3 stereo SLAM workbench')
    p.add_argument('--recordings', type=Path, help='folder that contains recordings (remembered for next time)')
    p.add_argument('--calibrations', type=Path, help='folder that contains calibrations (remembered for next time)')
    p.add_argument('--xcb', action='store_true', help='force X11/XWayland Qt backend (useful if Wayland EGL fails)')
    a = p.parse_args(argv)
    if a.xcb:
        os.environ['QT_QPA_PLATFORM'] = 'xcb'
    if sys.platform == 'darwin':
        QSurfaceFormat.setDefaultFormat(default_format())
    app = QApplication(sys.argv[:1])
    app.setApplicationName('SLAMV3')
    app.setStyleSheet(STYLE)
    from .main_window import MainWindow
    from .state import AppState
    state = AppState()
    if a.recordings:
        state.set_root(a.recordings)
    if a.calibrations:
        state.set_calibrations_root(a.calibrations)
    window = MainWindow(state)
    window.show()
    return app.exec()
