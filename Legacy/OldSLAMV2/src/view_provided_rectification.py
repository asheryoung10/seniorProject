"""Diagnostic playback using supplied rectification unchanged; no SLAM poses."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys

import cv2
from PySide6.QtWidgets import QApplication, QLabel

from calibration_validation import inspect_calibration, rectification_maps
from features import detect_orb
from recording_preview import RecordingPreviewSession
from view_stereo_export_2 import RecordingViewer


class RectificationPreviewSession(RecordingPreviewSession):
    def __init__(self, root, calibration_file, sequence='stereo_export_2', start=0, frames=None):
        self.model = json.loads(Path(calibration_file).read_text())
        if Path(root).resolve() != Path(self.model['source']).resolve():
            raise ValueError('Provided calibration source does not match the recording')
        self.maps = rectification_maps(self.model)
        super().__init__(root, sequence=sequence, start=start, frames=frames)

    def load_images(self):
        images = [cv2.imread(str(path), 0) for path in self.pairs[self.index][1:]]
        size = tuple(self.model['image_size'][::-1])
        if any(image is None or image.shape != size for image in images):
            raise ValueError('Images do not match supplied calibration resolution')
        self.size = size
        self.left, self.right = [cv2.remap(image, *mapping, cv2.INTER_LINEAR)
                                 for image, mapping in zip(images, self.maps)]
        self.features = detect_orb(self.left, 3000)
        self.right_features = detect_orb(self.right, 3000)

    def packet(self, elapsed=0):
        packet = super().packet(elapsed)
        packet.update(image_mode='Supplied rectification - diagnostic only',
                      warning='Supplied calibration rejected for VO; playback only; no metric path')
        return packet


def create_viewer(args):
    factory = partial(RectificationPreviewSession, calibration_file=args.calibration)
    viewer = RecordingViewer(args, factory, source_name='Supplied rectification')
    viewer.setWindowTitle('Provided Rectification | DIAGNOSTIC ONLY - No SLAM')
    model = json.loads(Path(args.calibration).read_text())
    report = inspect_calibration(model)
    label = QLabel(f'DIAGNOSTIC ONLY | Baseline {report["baseline_m"]:.3f} m '
                   f'(expected {report["expected_baseline_m"]:.3f} m) | '
                   f'{report["rectified_disparity_axis"]} stereo | VO disabled')
    label.setWordWrap(True)
    label.setStyleSheet('color: #b12626; font-weight: bold; padding: 4px;')
    viewer.centralWidget().layout().insertWidget(2, label)
    return viewer


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/Users/kyuwonhwang/Downloads/stereo_export 2')
    parser.add_argument('--calibration', default=str(project/'results'/'provided_calibration'/'stereo_calibration.json'))
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--frames', type=int, default=None)
    args = parser.parse_args()
    args.sequence = 'stereo_export_2'
    app = QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    viewer = create_viewer(args)
    viewer.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
