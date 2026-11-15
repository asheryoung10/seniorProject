"""Export recorded stereo frames as a raw/rectified comparison movie, not live capture."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--fps', type=float, default=15.)
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error('FPS must be positive')
    root, directory = Path(args.data_root), Path(args.calibration_dir)
    with (root / 'timestamps.csv').open(newline='') as stream:
        pairs = [row for row in csv.reader(stream) if (root / row[1]).is_file() and (root / row[2]).is_file()]
    timestamps = np.array([int(row[0]) for row in pairs], np.int64)
    seconds = (timestamps - timestamps[0]) / 1e9
    maps = np.load(directory / 'rectification_maps.npz')
    model = json.loads((directory / 'stereo_calibration.json').read_text())
    width, height = model['image_size']
    output = directory / 'calibration_demo.mp4'
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), args.fps,
                             (width * 2, height * 2 + 64))
    if not writer.isOpened():
        raise RuntimeError('MP4 encoder could not be opened')
    try:
        for timestamp in np.arange(0, seconds[-1] + 1 / args.fps, 1 / args.fps):
            # Reproduce dataset timing approximately via nearest-frame resampling.
            index = int(np.argmin(np.abs(seconds - timestamp)))
            row = pairs[index]
            images = [cv2.imread(str(root / row[i]), 0) for i in [1, 2]]
            if any(im is None for im in images):
                raise RuntimeError('Cannot decode image')
            raw = cv2.cvtColor(cv2.hconcat(images), cv2.COLOR_GRAY2BGR)
            rectified = cv2.cvtColor(cv2.hconcat([
                cv2.remap(images[0], maps['left_x'], maps['left_y'], cv2.INTER_LINEAR),
                cv2.remap(images[1], maps['right_x'], maps['right_y'], cv2.INTER_LINEAR)]), cv2.COLOR_GRAY2BGR)
            for y in range(25, height, 40):
                cv2.line(rectified, (0, y), (2 * width - 1, y), (40, 200, 70), 1)
            bars = [np.full((32, 2 * width, 3), 245, np.uint8) for _ in range(2)]
            labels = [f'RECORDED OV9281 STEREO | Raw left / right | t={timestamp:.2f}s | frame {Path(row[1]).stem}',
                      'Rectified left / right | Preliminary calibration | No VO trajectory estimated here']
            for bar, label in zip(bars, labels):
                cv2.putText(bar, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
            writer.write(cv2.vconcat([bars[0], raw, bars[1], rectified]))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(output))
    success, first = capture.read()
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if not success or count < 2:
        raise RuntimeError('Video export verification failed')
    print(f'Saved {count} frames: {output}')


if __name__ == '__main__':
    main()
