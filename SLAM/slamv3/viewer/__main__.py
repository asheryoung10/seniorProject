"""Standalone viewer for a SLAM run folder or any binary PLY point cloud.

    python3 -m slamv3.viewer ~/Downloads/<recording>/slamOutput/<run>
    python3 -m slamv3.viewer cloud.ply
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QSurfaceFormat
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSlider,
                               QVBoxLayout, QWidget)

from .cloud_view import CloudView, default_format
from .ply import read_ply


class ViewerWindow(QMainWindow):
    def __init__(self, path: Path, max_points: int = 4_000_000):
        super().__init__()
        self.setWindowTitle(f'SLAMV3 viewer - {path}')
        self.view = CloudView()
        info = QLabel()
        bar = QHBoxLayout()
        nav = QComboBox(); nav.addItems(['Minecraft Fly', 'Orbit'])
        nav.currentIndexChanged.connect(lambda i: self.view.set_fly_mode(i == 0))
        self.view.navModeChanged.connect(lambda on: (nav.blockSignals(True), nav.setCurrentIndex(0 if on else 1), nav.blockSignals(False)))
        traj = QCheckBox('Trajectory'); traj.setChecked(True)
        traj.toggled.connect(lambda on: (setattr(self.view, 'show_path', on), self.view.update()))
        colour = QComboBox(); colour.addItems(['Photo grey', 'Height colours'])
        colour.currentIndexChanged.connect(lambda i: (setattr(self.view, 'colour_mode', i), self.view.update()))
        size = QSlider(Qt.Horizontal); size.setRange(1, 10); size.setValue(3); size.setFixedWidth(80)
        size.valueChanged.connect(lambda v: (setattr(self.view, 'point_size', float(v)), self.view.update()))
        top = QPushButton('Top'); top.clicked.connect(self.view.view_top)
        reset = QPushButton('Reset'); reset.clicked.connect(self.view.reset_view)
        speed = QLabel(f'{self.view.fly_speed:.1f} m/s')
        self.view.flySpeedChanged.connect(lambda v: speed.setText(f'{v:.1f} m/s'))
        for w in (nav, traj, QLabel('Colour'), colour, QLabel('Size'), size, top, reset, speed):
            bar.addWidget(w)
        bar.addStretch(1)
        hint = QLabel('Fly: Drag look · WASD move · Space/E up · Shift/C/Q down · Ctrl sprint · Wheel speed · F toggle Orbit')
        hint.setStyleSheet('color:#8b95a8; font-size:11px;')
        layout = QVBoxLayout()
        layout.addLayout(bar); layout.addWidget(self.view, 1); layout.addWidget(hint); layout.addWidget(info)
        central = QWidget(); central.setLayout(layout)
        self.setCentralWidget(central)

        path = Path(path)
        if path.suffix.lower() == '.ply':
            xyz, rgb = read_ply(path)
            info.setText(f'{len(xyz):,} points')
        else:
            from ..slam.output import SlamRun
            run = SlamRun.load(path)
            traj_data = run.trajectory().piece(0)
            index = {int(f): k for k, f in enumerate(traj_data.frames)}
            loops = [(index[a], index[b]) for a, b in run.loops() if a in index and b in index]
            self.view.set_trajectory(traj_data.poses, traj_data.frames, loops)
            cloud = run.cloud(max_points)
            xyz, rgb = cloud if cloud is not None else (traj_data.centres, None)
            info.setText(f'{run.name}: {run.summary()}')
        if rgb is not None:
            self.view.set_cloud(xyz, rgb)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(min(1200, int(avail.width() * 0.90)), min(780, int(avail.height() * 0.88)))
        else:
            self.resize(1100, 720)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('path', type=Path, help='slamOutput run folder or .ply file')
    p.add_argument('--max-points', type=int, default=4_000_000)
    a = p.parse_args(argv)
    if sys.platform == 'darwin':
        QSurfaceFormat.setDefaultFormat(default_format())
    app = QApplication(sys.argv[:1])
    w = ViewerWindow(a.path.expanduser(), a.max_points)
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
