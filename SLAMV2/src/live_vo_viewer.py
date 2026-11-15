"""Play KITTI stereo frames and compute the trajectory incrementally."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QSizePolicy, QSplitter, QStyle, QTabWidget, QVBoxLayout, QWidget,
)

from dense_depth import colorize_depth
from live_session import StereoPlaybackSession


class Worker(QObject):
    loaded = Signal(object)
    updated = Signal(object)
    failed = Signal(str)

    def __init__(self, session_factory=StereoPlaybackSession):
        super().__init__()
        self.session = None
        self.session_factory = session_factory

    @Slot(object)
    def initialize(self, options):
        self.session = None
        try:
            self.session = self.session_factory(**options)
            self.loaded.emit(self.session.packet())
        except Exception as error:
            self.failed.emit(str(error))

    @Slot()
    def step(self):
        try:
            if self.session is None:
                raise RuntimeError('Load a sequence first')
            self.updated.emit(self.session.step())
        except Exception as error:
            self.failed.emit(str(error))


class Viewer(QMainWindow):
    load_requested = Signal(object)
    step_requested = Signal()

    def __init__(self, args, session_factory=StereoPlaybackSession, source_name='KITTI', show_ground_truth=True,
                 enable_3d=True):
        super().__init__()
        self.args = args
        self.source_name = source_name
        self.running = self.busy = self.finished = self.broken = False
        self.packet_data = None
        self.poses, self.truths, self.records = [], [], []
        self.current_segment = None
        self.last_display = None
        self.setWindowTitle(f'{source_name} | Video + Experimental VO')
        self.resize(1440, 850)
        self.setMinimumSize(850, 560)
        root = QWidget()
        layout = QVBoxLayout(root)
        self.setCentralWidget(root)
        toolbar = QHBoxLayout()
        self.root_edit = QLineEdit(str(args.data_root))
        self.root_edit.setToolTip(f'{source_name} recording root')
        browse = QPushButton()
        browse.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        browse.setToolTip('Choose recording root')
        browse.clicked.connect(self.browse)
        self.sequence = QLineEdit(args.sequence)
        self.sequence.setMaximumWidth(55)
        self.sequence.setToolTip('KITTI sequence ID')
        self.load_button = QPushButton('Load Sequence')
        self.load_button.clicked.connect(self.load_sequence)
        toolbar.addWidget(QLabel(source_name))
        toolbar.addWidget(self.root_edit, 1)
        toolbar.addWidget(browse)
        toolbar.addWidget(self.sequence)
        toolbar.addWidget(self.load_button)
        self.sequence.setVisible(show_ground_truth)
        layout.addLayout(toolbar)
        controls = QHBoxLayout()
        self.play = self.icon_button(QStyle.StandardPixmap.SP_MediaPlay, 'Play / pause', self.toggle_play)
        self.step_button = self.icon_button(QStyle.StandardPixmap.SP_MediaSkipForward, 'Process next frame', self.single_step)
        self.reset = self.icon_button(QStyle.StandardPixmap.SP_BrowserReload, 'Reset to first requested frame', self.load_sequence)
        self.save = self.icon_button(QStyle.StandardPixmap.SP_DialogSaveButton, 'Export current trajectory and metrics', self.export)
        self.speed = QComboBox()
        for label, value in [('0.5x', .5), ('1x', 1.), ('2x', 2.), ('As fast as possible', 0.)]:
            self.speed.addItem(label, value)
        self.speed.setCurrentIndex(1)
        self.overlay = QCheckBox('ORB points')
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(self.render_images)
        self.depth_view = QCheckBox('Depth map')
        self.depth_view.setToolTip('Show the SGBM depth of the left camera in place of the right image')
        self.depth_view.toggled.connect(self.render_images)
        self.show_truth = QCheckBox('Ground truth')
        self.show_truth.setChecked(True)
        self.show_truth.setVisible(show_ground_truth)
        self.show_truth.toggled.connect(self.refresh_plot)
        for control in [self.play, self.step_button, self.reset, self.save, self.speed, self.overlay,
                        self.depth_view, self.show_truth]:
            controls.addWidget(control)
        controls.addStretch()
        layout.addLayout(controls)
        split = QSplitter(Qt.Orientation.Horizontal)
        video_widget = QWidget()
        video_layout = QVBoxLayout(video_widget)
        video_layout.setContentsMargins(0, 0, 0, 0)
        self.left_label, self.right_label = QLabel(), QLabel()
        for title, label in [('Left camera', self.left_label), ('Right camera', self.right_label)]:
            video_layout.addWidget(QLabel(title))
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(200, 100)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            label.setStyleSheet('background:#161616; color:white;')
            video_layout.addWidget(label, 1)
        split.addWidget(video_widget)
        pg.setConfigOption('foreground', '#333333')
        self.plot = pg.PlotWidget()
        self.plot.setBackground('w')
        self.plot.setLabel('bottom', 'X', units='m')
        self.plot.setLabel('left', 'Z', units='m')
        # Keep both axes in meters instead of independently switching to mm/cm.
        for side in ['bottom', 'left']:
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        self.plot.setTitle('Trajectory from first requested frame' if show_ground_truth
                           else 'Experimental estimate only - no ground truth')
        self.plot.showGrid(x=True, y=True, alpha=.2)
        self.plot.setAspectLocked(True)
        self.trajectory_half_span = 2.0
        self.plot.disableAutoRange()
        self.plot.setRange(xRange=(-2, 2), yRange=(-2, 2), padding=0)
        self.plot.addLegend()
        self.truth_curve = self.plot.plot(pen=pg.mkPen('#404040', width=2),
                                          name='KITTI ground truth' if show_ground_truth else None)
        self.estimate_curve = self.plot.plot(pen=pg.mkPen('#d43c3c', width=2), name='Stereo VO estimate')
        self.marker = self.plot.plot(pen=None, symbol='o', symbolBrush='#1b985c', symbolSize=9)
        self.map3d = None
        self.xyz_plot = None
        if enable_3d:
            from trajectory_3d import Trajectory3DWidget
            self.view_tabs = QTabWidget()
            self.map3d = Trajectory3DWidget()
            self.view_tabs.addTab(self.map3d, '3D map')
            self.view_tabs.addTab(self.plot, 'X-Z trajectory')
            self.xyz_plot = pg.PlotWidget(background='w')
            self.xyz_plot.setLabel('bottom', 'Frame')
            self.xyz_plot.setLabel('left', 'Position', units='m')
            self.xyz_plot.getAxis('left').enableAutoSIPrefix(False)
            self.xyz_plot.showGrid(x=True, y=True, alpha=.2)
            self.xyz_plot.addLegend()
            self.xyz_curves = [self.xyz_plot.plot(pen=pg.mkPen(color, width=2), name=axis)
                               for axis, color in [('X', '#cd4942'), ('Y', '#26865f'), ('Z', '#3978bc')]]
            self.view_tabs.addTab(self.xyz_plot, 'X / Y / Z position')
            split.addWidget(self.view_tabs)
        else:
            split.addWidget(self.plot)
        split.setSizes([850, 550])
        layout.addWidget(split, 1)
        self.status = QLabel(f'Loading {source_name} playback...')
        self.status.setWordWrap(True)
        self.metrics = QLabel('')
        self.metrics.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self.metrics)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.request_step)
        self.thread = QThread(self)
        self.worker = Worker(session_factory)
        self.worker.moveToThread(self.thread)
        self.load_requested.connect(self.worker.initialize)
        self.step_requested.connect(self.worker.step)
        self.worker.loaded.connect(self.loaded)
        self.worker.updated.connect(self.updated)
        self.worker.failed.connect(self.failed)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.start()
        QTimer.singleShot(0, self.load_sequence)

    def icon_button(self, icon, tooltip, callback):
        button = QPushButton()
        button.setIcon(self.style().standardIcon(icon))
        button.setToolTip(tooltip)
        button.setFixedSize(36, 32)
        button.clicked.connect(callback)
        return button

    def browse(self):
        folder = QFileDialog.getExistingDirectory(self, 'Recording root', self.root_edit.text())
        if folder:
            self.root_edit.setText(folder)

    def sync_controls(self):
        ready = self.packet_data is not None and not self.finished and not self.broken
        self.play.setEnabled(ready)
        self.step_button.setEnabled(ready and not self.running and not self.busy)
        self.reset.setEnabled(not self.busy)
        self.load_button.setEnabled(not self.busy)
        self.save.setEnabled(bool(self.poses))
        self.play.setIcon(self.style().standardIcon(
            QStyle.StandardPixmap.SP_MediaPause if self.running else QStyle.StandardPixmap.SP_MediaPlay))

    @Slot()
    def load_sequence(self):
        if self.busy:
            return
        self.running, self.busy = False, True
        self.finished = self.broken = False
        self.timer.stop()
        self.packet_data = None
        self.poses, self.truths, self.records = [], [], []
        self.current_segment = None
        if self.map3d is not None:
            self.map3d.reset()
        self.last_display = None
        self.active_sequence = self.sequence.text().strip().zfill(2)
        self.trajectory_half_span = 2.0
        self.plot.setRange(xRange=(-2, 2), yRange=(-2, 2), padding=0)
        self.status.setText('Loading sequence...')
        self.metrics.clear()
        self.left_label.clear()
        self.right_label.clear()
        self.refresh_plot()
        self.sync_controls()
        self.load_requested.emit(dict(root=self.root_edit.text(), sequence=self.active_sequence,
                                      start=self.args.start, frames=self.args.frames))

    @Slot(object)
    def loaded(self, packet):
        self.busy = False
        self.accept_packet(packet)
        self.status.setText(f'{self.source_name} | Ready | {packet["timing"]}')
        if packet['warning']:
            self.status.setText(self.status.text() + f' | {packet["warning"]}')
        self.sync_controls()

    def toggle_play(self):
        self.running = not self.running
        if self.running:
            self.status.setText(f'{self.source_name} | Running')
            if not self.busy:
                self.timer.start(0)
        else:
            self.timer.stop()
            self.status.setText(f'{self.source_name} | Paused')
        self.sync_controls()

    def single_step(self):
        self.request_step()

    @Slot()
    def request_step(self):
        if self.busy or self.finished or self.broken or self.packet_data is None:
            return
        self.busy = True
        self.request_time = perf_counter()
        self.sync_controls()
        self.step_requested.emit()

    @Slot(object)
    def updated(self, packet):
        self.busy = False
        self.accept_packet(packet)
        if self.finished:
            self.running = False
            self.status.setText(f'{self.source_name} | Finished')
        elif self.running:
            speed = self.speed.currentData()
            target = packet['interval'] / speed if speed else 0
            delay = max(0, target - (perf_counter() - self.request_time))
            self.timer.start(round(delay * 1000))
        if packet.get('tracking_warning'):
            if packet.get('segment') is not None:
                self.status.setText(f'{packet["tracking_state"].capitalize()} | {packet["tracking_warning"]}')
            else:
                prefix = 'Finished playback' if self.finished else 'Preview only'
                self.status.setText(f'{prefix} | {packet["tracking_warning"]} | Reset to retry VO')
        self.sync_controls()

    def accept_packet(self, packet):
        now = perf_counter()
        display_fps = 0 if self.last_display is None else 1 / max(now - self.last_display, 1e-6)
        self.last_display = now
        self.packet_data = packet
        self.finished = packet['finished']
        segment = packet.get('segment')
        if packet['pose'] is not None and segment is not None and segment != self.current_segment:
            # A new segment has its own origin: never draw it on top of the previous one.
            if self.current_segment is not None:
                self.poses = []
                if self.map3d is not None:
                    self.map3d.reset()
            self.current_segment = segment
        if packet['pose'] is not None:
            self.poses.append(packet['pose'])
        if self.map3d is not None:
            self.map3d.ingest(packet)
        if packet['truth'] is not None:
            self.truths.append(packet['truth'])
        self.records.append({key: packet[key] for key in
                             ['index', 'timestamp', 'compute_ms', 'inliers', 'correspondences', 'reprojection']})
        self.records[-1]['pose_available'] = packet['pose'] is not None
        if segment is not None:
            self.records[-1].update(segment=segment if packet['pose'] is not None else None,
                                    tracking_state=packet['tracking_state'])
            if packet['pose'] is not None:
                self.records[-1]['pose_3x4'] = np.asarray(packet['pose'])[:3].round(6).tolist()
        if 'source_frame_id' in packet:
            self.records[-1]['source_frame_id'] = packet['source_frame_id']
        if packet.get('dense_valid_fraction') is not None:
            self.records[-1]['dense_valid_fraction'] = packet['dense_valid_fraction']
            self.records[-1]['dense_points_added'] = int(len(packet['dense_points_world']))
        self.render_images()
        self.refresh_plot()
        if packet['pose'] is not None:
            x, y, z = packet['pose'][:3, 3]
            position = f'Position X {x:.2f}, Y {y:.2f}, Z {z:.2f} m'
            if segment is not None:
                position = f'Segment {segment} ({packet["tracking_state"]}) | ' + position
        else:
            position = 'Preview only | camera position unavailable'
        compute = packet['compute_ms']
        self.metrics.setText(
            f'Pair {packet["index"]} / {packet["end"]}'
            + (f' (file {packet["source_frame_id"]})' if 'source_frame_id' in packet else '')
            + f' | Recording time {packet["timestamp"]:.2f}s | '
            f'Processing {compute:.1f} ms ({1000 / compute if compute else 0:.1f} FPS capacity) | '
            f'Display {display_fps:.1f} FPS | Inliers {packet["inliers"]}/{packet["correspondences"]} | '
            f'{position}')

    def render_images(self):
        if self.packet_data is None:
            return
        for key, label in [('left', self.left_label), ('right', self.right_label)]:
            frame = self.packet_data[key]
            if key == 'right' and self.depth_view.isChecked() and self.packet_data.get('depth') is not None:
                frame = np.ascontiguousarray(colorize_depth(self.packet_data['depth']))
                image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format.Format_RGB888).copy()
            elif self.overlay.isChecked():
                keypoints = self.packet_data['keypoints' if key == 'left' else 'right_keypoints']
                frame = cv2.drawKeypoints(frame, keypoints, None, color=(0, 220, 80))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format.Format_RGB888).copy()
            else:
                image = QImage(frame.data, frame.shape[1], frame.shape[0], frame.strides[0], QImage.Format.Format_Grayscale8).copy()
            label.setPixmap(QPixmap.fromImage(image).scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                          Qt.TransformationMode.SmoothTransformation))

    def refresh_plot(self):
        if self.map3d is not None:
            self.map3d.update_poses(self.poses, self.truths, self.show_truth.isChecked())
        if self.xyz_plot is not None:
            values = np.asarray(self.poses)[:, :3, 3] if self.poses else np.empty((0, 3))
            # Only the current segment is drawn (segment is None without recovery).
            indices = [record['index'] for record in self.records
                       if record['pose_available'] and record.get('segment') == self.current_segment]
            for i, curve in enumerate(self.xyz_curves):
                curve.setData(indices, values[:, i])
        if not self.poses:
            for curve in [self.estimate_curve, self.truth_curve, self.marker]:
                curve.setData([], [])
            return
        poses = np.asarray(self.poses)
        # Expand only when needed; do not refit the viewport after every frame.
        extent = float(np.max(np.abs(poses[:, [0, 2], 3])))
        if extent > .9 * self.trajectory_half_span:
            while extent > .9 * self.trajectory_half_span:
                self.trajectory_half_span *= 2
            span = self.trajectory_half_span
            self.plot.setRange(xRange=(-span, span), yRange=(-span, span), padding=0)
        self.estimate_curve.setData(poses[:, 0, 3], poses[:, 2, 3])
        self.marker.setData([poses[-1, 0, 3]], [poses[-1, 2, 3]])
        if self.truths and self.show_truth.isChecked():
            truth = np.asarray(self.truths)
            self.truth_curve.setData(truth[:, 0, 3], truth[:, 2, 3])
        else:
            self.truth_curve.setData([], [])

    @Slot(str)
    def failed(self, message):
        self.busy = self.running = False
        self.broken = True
        self.timer.stop()
        self.status.setText(f'Stopped: {message}')
        self.sync_controls()

    def export(self):
        folder = QFileDialog.getExistingDirectory(self, 'Export current run')
        if not folder:
            return
        try:
            output = Path(folder)
            np.savetxt(output / 'live_estimated_poses.txt', np.asarray(self.poses)[:, :3, :].reshape(-1, 12))
            metadata = dict(source=self.source_name, sequence=self.active_sequence, start=self.args.start,
                            ground_truth_available=bool(self.truths),
                            status=('tracking_lost' if any(not r['pose_available'] for r in self.records)
                                    else 'failed' if self.broken else 'complete' if self.finished else 'partial'),
                            preview_only_frames=sum(not r['pose_available'] for r in self.records),
                            segments=sorted({r['segment'] for r in self.records if r.get('segment')}),
                            exported_map_and_trajectory_segment=self.current_segment,
                            segment_note='Each segment has its own origin; segments are not connected.',
                            records=self.records)
            (output / 'live_metrics.json').write_text(json.dumps(metadata, indent=2) + '\n')
            posed = [r for r in self.records if 'pose_3x4' in r]
            if posed:
                with (output / 'live_segment_poses.csv').open('w') as stream:
                    stream.write('source_frame_id,segment,tracking_state,' +
                                 ','.join(f'r{i}{j}' if j < 3 else f't{i}' for i in range(3) for j in range(4)) + '\n')
                    for r in posed:
                        values = ','.join(f'{v:.6f}' for v in np.ravel(r['pose_3x4']))
                        stream.write(f'{r.get("source_frame_id", r["index"])},{r["segment"]},{r["tracking_state"]},{values}\n')
            ImageExporter(self.plot.plotItem).export(str(output / 'live_trajectory.png'))
            if self.map3d is not None:
                self.map3d.point_map.export_ply(output / 'live_sparse_map.ply')
                if self.map3d.dense_map.voxels:
                    self.map3d.dense_map.export_ply(output / 'live_dense_map.ply')
                self.map3d.figure.savefig(output / 'live_map_3d.png', dpi=150)
            self.status.setText(f'Exported {len(self.poses)} poses to {output}')
        except Exception as error:
            QMessageBox.warning(self, 'Export failed', str(error))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'left_label'):
            self.render_images()

    def closeEvent(self, event):
        self.running = False
        self.timer.stop()
        self.thread.quit()
        # One step is bounded; finish it before destroying the worker thread.
        self.thread.wait()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['export', 'kitti'], default='export')
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--calibration-dir', default=str(Path(__file__).resolve().parents[1] / 'results' / 'ov9281_calibration'))
    parser.add_argument('--sequence', default='00')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--frames', type=int, default=None, help='Default: entire remaining sequence')
    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = ('/Users/kyuwonhwang/Downloads/stereo_export' if args.source == 'export'
                          else str(Path(__file__).resolve().parents[2]))
    app = QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    if args.source == 'export':
        from functools import partial
        from export_session import ExportPlaybackSession
        args.sequence = 'stereo_export'
        viewer = Viewer(args, partial(ExportPlaybackSession, calibration_dir=args.calibration_dir,
                                      continue_preview=True),
                        source_name='OV9281 stereo_export', show_ground_truth=False)
    else:
        viewer = Viewer(args)
    viewer.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
