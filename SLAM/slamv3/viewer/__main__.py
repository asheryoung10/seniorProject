"""Standalone viewer for a SLAM run folder or any binary PLY point cloud.

    python3 -m slamv3.viewer ~/Downloads/<recording>/slamOutput/<run>
    python3 -m slamv3.viewer cloud.ply
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QSurfaceFormat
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
        traj = QCheckBox('Trajectory'); traj.setChecked(True)
        traj.toggled.connect(lambda on: (setattr(self.view, 'show_path', on), self.view.update()))
        colour = QComboBox(); colour.addItems(['Photo grey', 'Height colours'])
        colour.currentIndexChanged.connect(lambda i: (setattr(self.view, 'colour_mode', i), self.view.update()))
        size = QSlider(Qt.Horizontal); size.setRange(1, 10); size.setValue(3)
        size.valueChanged.connect(lambda v: (setattr(self.view, 'point_size', float(v)), self.view.update()))
        top = QPushButton('Top view'); top.clicked.connect(self.view.view_top)
        reset = QPushButton('Reset view'); reset.clicked.connect(self.view.reset_view)
        for w in (traj, QLabel('Colour'), colour, QLabel('Point size'), size, top, reset):
            bar.addWidget(w)
        bar.addStretch(1)
        layout = QVBoxLayout()
        layout.addLayout(bar); layout.addWidget(self.view, 1); layout.addWidget(info)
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
        self.resize(1300, 850)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('path', type=Path, help='slamOutput run folder or .ply file')
    p.add_argument('--max-points', type=int, default=4_000_000)
    a = p.parse_args(argv)
    QSurfaceFormat.setDefaultFormat(default_format())
    app = QApplication(sys.argv[:1])
    w = ViewerWindow(a.path.expanduser(), a.max_points)
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
