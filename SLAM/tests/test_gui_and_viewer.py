"""Tests for Minecraft-style fly navigation in CloudView and laptop-friendly GUI layout."""
import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from slamv3.gui.app import STYLE
from slamv3.gui.main_window import MainWindow
from slamv3.gui.state import AppState
from slamv3.viewer.cloud_view import CloudView

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]


def _app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(STYLE)
    return app


def test_minecraft_fly_navigation():
    _app()
    view = CloudView()
    assert view.fly_mode is True
    view.up = np.array([0.0, -1.0, 0.0])
    view.eye = np.array([0.0, 0.0, 0.0])
    view.look_yaw = 0.0
    view.look_pitch = -0.8   # pitched down strongly: W should still stay horizontal!

    # W moves horizontally forward (zero component along `up`)
    start_eye = view.eye.copy()
    view.keys = {Qt.Key_W}
    view.step_fly(0.5)
    delta = view.eye - start_eye
    assert abs(float(delta @ view.up)) < 1e-9, delta
    assert np.isclose(np.linalg.norm(delta), view.fly_speed * 0.5, atol=1e-6)

    # Space moves straight +up; Shift/C/Q move straight -up
    before_up = view.eye.copy()
    view.keys = {Qt.Key_Space}
    view.step_fly(0.5)
    assert np.allclose(view.eye - before_up, view.up * (view.fly_speed * 0.5))

    before_down = view.eye.copy()
    view.keys = {Qt.Key_Shift}
    view.step_fly(0.5)
    assert np.allclose(view.eye - before_down, -view.up * (view.fly_speed * 0.5))

    # Ctrl sprint multiplies speed by 3x
    before_sprint = view.eye.copy()
    view.keys = {Qt.Key_D}
    view.sprint = True
    view.step_fly(0.5)
    assert np.isclose(np.linalg.norm(view.eye - before_sprint), view.fly_speed * 3.0 * 0.5, atol=1e-6)
    view.sprint = False
    view.keys.clear()

    # Left-drag in Fly mode turns head in place without translating eye
    eye_before_look = view.eye.copy()
    yaw_before = view.look_yaw
    view.last = QPointF(100, 100)
    ev = QMouseEvent(QMouseEvent.MouseMove, QPointF(140, 80), QPointF(140, 80), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    view.mouseMoveEvent(ev)
    assert np.allclose(view.eye, eye_before_look)
    assert view.look_yaw != yaw_before

    # Mouse wheel adjusts fly speed in Fly mode
    old_speed = view.fly_speed
    wev = QWheelEvent(QPointF(100, 100), QPointF(100, 100), QPointF(0, 0).toPoint(), QPointF(0, 120).toPoint(),
                      Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    view.wheelEvent(wev)
    assert view.fly_speed > old_speed

    # Seamless Fly <-> Orbit switch preserves eye and forward direction
    eye_fly, tgt_fly, _ = view.eye_target_up()
    fwd_fly = (tgt_fly - eye_fly) / np.linalg.norm(tgt_fly - eye_fly)
    view.set_fly_mode(False)
    eye_orb, tgt_orb, _ = view.eye_target_up()
    fwd_orb = (tgt_orb - eye_orb) / np.linalg.norm(tgt_orb - eye_orb)
    assert np.allclose(eye_fly, eye_orb, atol=1e-5)
    assert np.allclose(fwd_fly, fwd_orb, atol=1e-5)


def test_gui_laptop_fit_and_no_calibration_tooling():
    _app()
    state = AppState(
        root=WORKSPACE / 'recordings' if (WORKSPACE / 'recordings').is_dir() else None,
        calibrations_root=WORKSPACE / 'calibrations' if (WORKSPACE / 'calibrations').is_dir() else None,
    )
    win = MainWindow(state)
    try:
        # 4 tabs only (no Calibration tooling tab)
        assert win.tabs.count() == 4
        titles = [win.tabs.tabText(i) for i in range(4)]
        assert all('Calibration' not in t for t in titles), titles

        # Calibration and recording folders populated when present in workspace
        if (WORKSPACE / 'calibrations').is_dir():
            assert len(state.calibrations) >= 1
            assert win.cal_list.count() == len(state.calibrations)
        if (WORKSPACE / 'recordings').is_dir():
            assert len(state.sources) >= 1
            assert win.list.count() == len(state.sources)

        # Must fit comfortably on a 1280x720 laptop screen across all tabs
        for i in range(win.tabs.count()):
            win.tabs.setCurrentIndex(i)
            msh = win.minimumSizeHint()
            assert msh.width() <= 1050, f'tab {i} ({titles[i]}) min width {msh.width()} > 1050'
            assert msh.height() <= 660, f'tab {i} ({titles[i]}) min height {msh.height()} > 660'

        win.resize(1280, 720)
        assert win.width() <= 1280 and win.height() <= 720
        win.resize(1024, 640)
        assert win.width() <= 1024 and win.height() <= 640
    finally:
        win.close()
        win.deleteLater()
        QApplication.processEvents()
