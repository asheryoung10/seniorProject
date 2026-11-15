"""Audit and optionally export only this raw stereo + quaternion recording."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from features import detect_orb
from recording_preview import RecordingPreviewSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/Users/kyuwonhwang/Downloads/stereo_export 2')
    parser.add_argument('--output', default=str(Path(__file__).resolve().parents[1] / 'results' / 'stereo_export_2'))
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    session = RecordingPreviewSession(args.data_root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    ns = np.array([pair[0] for pair in session.pairs], np.int64)
    seconds = (ns - ns[0]) / 1e9
    orientation_rows = []
    for timestamp, pair in zip(ns, session.pairs):
        q, angle = session.sensor_orientation(timestamp)
        orientation_rows.append(dict(frame_id=int(pair[1].stem), time_s=(timestamp-ns[0])/1e9,
                                     sensor_angle_deg='' if angle is None else angle))
    with (output / 'sensor_orientation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(orientation_rows[0]))
        writer.writeheader(); writer.writerows(orientation_rows)
    report = dict(source=str(session.root), image_pairs=len(session.pairs), image_size=list(session.size[::-1]),
                  missing_pairs=session.missing, duration_s=float(seconds[-1]),
                  valid_quaternion_samples=len(session.imu_times), rejected_quaternion_samples=session.invalid_imu_rows,
                  image_pairs_with_imu_overlap=sum(row['sensor_angle_deg'] != '' for row in orientation_rows),
                  quaternion_order='w,x,y,z', quaternion_reference='first valid sensor sample',
                  clock_assumption='shared nanosecond timestamp domain; not independently verified',
                  raw_images=True, calibration_available=False, camera_pose_available=False,
                  ground_truth_available=False, note='Quaternion orientation does not provide camera translation or an independently verified camera attitude.')
    (output / 'recording_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if args.video:
        height, width = session.size
        path = output / 'stereo_export_2_orb_preview.mp4'
        fps = 15.
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (2*width, height+32))
        if not writer.isOpened():
            raise RuntimeError('Video encoder unavailable')
        try:
            for timestamp in np.arange(0, seconds[-1] + 1/fps, 1/fps):
                index = int(np.argmin(np.abs(seconds-timestamp)))
                frame = session.pairs[index]
                draws = []
                for filename in frame[1:]:
                    image = cv2.imread(str(filename), 0)
                    if image is None or image.shape != session.size:
                        raise RuntimeError(f'Invalid image: {filename}')
                    points, _ = detect_orb(image, 3000)
                    draws.append(cv2.drawKeypoints(image, points, None, color=(0,220,80)))
                _, angle = session.sensor_orientation(frame[0])
                label = f'RAW stereo_export 2 | Left / Right ORB | t={timestamp:.2f}s | '
                label += 'IMU unavailable' if angle is None else f'Sensor rotation {angle:.1f} deg'
                bar = np.full((32, 2*width, 3), 245, np.uint8)
                cv2.putText(bar, label, (10,23), cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA)
                writer.write(cv2.vconcat([bar,cv2.hconcat(draws)]))
        finally:
            writer.release()
        capture = cv2.VideoCapture(str(path))
        ok, _ = capture.read()
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if not ok or count < 2:
            raise RuntimeError('Video verification failed')
        print(f'Video: {path} ({count} frames at {fps} FPS)')


if __name__ == '__main__':
    main()
