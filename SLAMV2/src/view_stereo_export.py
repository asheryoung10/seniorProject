"""Native Python stereo VO viewer using an explicit recording and calibration."""

import argparse
from functools import partial
from pathlib import Path
import sys

from PySide6.QtWidgets import QApplication

from export_session import ExportPlaybackSession
from live_vo_viewer import Viewer


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/Users/kyuwonhwang/Downloads/stereo_export')
    parser.add_argument('--calibration-dir', default=str(project / 'results' / 'ov9281_calibration'))
    parser.add_argument('--confirm-camera-setup', action='store_true',
                        help='Confirm unchanged cameras, stream order, lenses, focus, mounting and resolution when reusing calibration')
    parser.add_argument('--start', type=int, default=0, help='Index among available pairs, not source filename')
    parser.add_argument('--frames', type=int, default=None)
    parser.add_argument('--no-recovery', action='store_true',
                        help='Old behaviour: after the first tracking loss show images only')
    parser.add_argument('--max-gap', type=int, default=15,
                        help='Frames without a pose before a new, unconnected segment starts')
    parser.add_argument('--front-end', choices=['klt', 'orb'], default='klt',
                        help='Frame-to-frame tracking: KLT optical flow (default) or ORB descriptor matching. '
                             'Without recovery the original ORB pipeline is always used.')
    parser.add_argument('--max-depth', type=float, default=10.0, help='KLT stereo depth limit in meters')
    parser.add_argument('--no-local-map', action='store_true', help='Disable local-map fallback tracking')
    parser.add_argument('--no-dense-depth', action='store_true',
                        help='Skip SGBM depth maps and dense points (faster)')
    parser.add_argument('--stop-on-tracking-loss', action='store_true',
                        help='Stop playback on VO failure instead of continuing with images only')
    args = parser.parse_args()
    recovery = not (args.no_recovery or args.stop_on_tracking_loss)
    recording_name = Path(args.data_root).name
    args.sequence = recording_name.replace(' ', '_')
    app = QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    window = Viewer(args, session_factory=partial(ExportPlaybackSession, calibration_dir=args.calibration_dir,
                                                confirm_camera_setup=args.confirm_camera_setup,
                                                continue_preview=not args.stop_on_tracking_loss,
                                                dense_depth=not args.no_dense_depth,
                                                recovery=recovery, max_gap=args.max_gap,
                                                front_end=args.front_end if recovery else 'orb',
                                                max_depth_m=args.max_depth,
                                                local_map=recovery and not args.no_local_map),
                    source_name=f'OV9281 {recording_name}', show_ground_truth=False)
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
