"""Preview only stereo_export 2: raw stereo, ORB, and logged IMU rotation."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from live_vo_viewer import Viewer
from recording_preview import RecordingPreviewSession


class RecordingViewer(Viewer):
    def __init__(self, args, session_factory=RecordingPreviewSession, source_name='stereo_export 2'):
        self.sample_times, self.sensor_angles = [], []
        super().__init__(args, session_factory, source_name=source_name, show_ground_truth=False, enable_3d=False)
        self.setWindowTitle('stereo_export 2 | Raw Stereo + ORB + Sensor Rotation')
        self.plot.setLabel('bottom', 'Recording time', units='s')
        self.plot.setLabel('left', 'Rotation change', units='deg')
        self.plot.setTitle('IMU rotation from first valid sample - not a position path')
        self.plot.setAspectLocked(False)
        self.plot.setRange(xRange=(0, 10), yRange=(0, 180), padding=0)
        self.plot.plotItem.legend.removeItem(self.estimate_curve)
        self.plot.plotItem.legend.addItem(self.estimate_curve, 'Logged sensor rotation (0-180 deg)')
        self.overlay.setChecked(True)
        self.save.setToolTip('Export displayed sensor rotation samples; no camera poses')

    def load_sequence(self):
        if self.busy:
            return
        self.sample_times, self.sensor_angles = [], []
        super().load_sequence()
        self.plot.setRange(xRange=(0, 10), yRange=(0, 180), padding=0)

    def sync_controls(self):
        super().sync_controls()
        self.save.setEnabled(bool(self.records))

    def accept_packet(self, packet):
        now = perf_counter()
        fps = 0 if self.last_display is None else 1 / max(now - self.last_display, 1e-6)
        self.last_display = now
        self.packet_data = packet
        self.finished = packet['finished']
        self.sample_times.append(packet['timestamp'])
        self.sensor_angles.append(np.nan if packet['sensor_angle_deg'] is None else packet['sensor_angle_deg'])
        self.records.append({key: packet[key] for key in
                             ['source_frame_id', 'timestamp', 'quaternion', 'sensor_angle_deg', 'compute_ms']})
        self.render_images()
        self.refresh_plot()
        angle = 'No overlapping IMU sample' if packet['sensor_angle_deg'] is None else f'Sensor rotation {packet["sensor_angle_deg"]:.1f} deg'
        self.metrics.setText(f'File {packet["source_frame_id"]} | Pair {packet["index"] + 1}/{packet["end"] + 1} | '
                             f't={packet["timestamp"]:.2f}s | ORB left/right '
                             f'{len(packet["keypoints"])}/{len(packet["right_keypoints"])} | '
                             f'Preview compute {packet["compute_ms"]:.1f} ms | Display {fps:.1f} FPS | {angle} | '
                             f'{packet.get("image_mode", "Raw stereo")}; no depth or camera position estimate')

    def refresh_plot(self):
        self.estimate_curve.setData(self.sample_times, self.sensor_angles, connect='finite')
        if self.sample_times and np.isfinite(self.sensor_angles[-1]):
            self.marker.setData([self.sample_times[-1]], [self.sensor_angles[-1]])
        else:
            self.marker.setData([], [])
        if self.sample_times and self.sample_times[-1] > .95 * self.plot.viewRange()[0][1]:
            self.plot.setXRange(0, max(10, self.sample_times[-1] * 1.25), padding=0)

    def export(self):
        folder = QFileDialog.getExistingDirectory(self, 'Export displayed recording samples')
        if not folder:
            return
        try:
            report = dict(source=self.packet_data['source'],
                          camera_pose_available=False, ground_truth_available=False,
                          orientation_reference='first valid logged sensor quaternion',
                          clock_assumption='image and quaternion timestamps share a nanosecond clock; not independently verified',
                          records=self.records)
            (Path(folder) / 'sensor_rotation_preview.json').write_text(json.dumps(report, indent=2) + '\n')
            self.status.setText(f'Exported sensor rotation samples to {folder}')
        except Exception as error:
            QMessageBox.warning(self, 'Export failed', str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/Users/kyuwonhwang/Downloads/stereo_export 2')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--frames', type=int, default=None)
    args = parser.parse_args()
    args.sequence = 'stereo_export_2'
    app = QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    viewer = RecordingViewer(args)
    viewer.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
