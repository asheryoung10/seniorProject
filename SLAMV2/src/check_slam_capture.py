"""Quick go/no-go check of a SLAM walk recording, meant to run on site right after capture.

    python3 src/check_slam_capture.py --data-root ~/Downloads/slam_walk_YYYYMMDD

Checks only what the recording itself shows (no calibration, no tracking) and prints plain
instructions for anything that would break mapping:
- frame timing: rate, dropped frames, longest gap. On stereo_export 3, ORB-SLAM3 broke on
  4% of frames after intervals below 110 ms but on 15% after intervals above 170 ms
  (GLOBAL_MAP.md), so drops matter more than anything else;
- length, exposure (dark or saturated frames, left/right brightness mismatch) and
  motion-blur spikes (sharpness far below the recording's median);
- raw IMU in imu.csv: header timestamp_ns,gx,gy,gz,ax,ay,az, gyro in rad/s, accelerometer
  in m/s^2, on the same clock as timestamps.csv, >= 200 Hz, covering the whole video.
  quaternion.csv (orientation only) is not enough for stereo-inertial SLAM;
- whether the walk returns to its start (ORB + fundamental-matrix RANSAC between the
  first and last seconds; >= 60 inliers, the same threshold that confirmed revisits on
  stereo_export 3, where unrelated views gave a median of 16).
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from calibration_targets import read_stereo_export

IMU_COLUMNS = ['timestamp_ns', 'gx', 'gy', 'gz', 'ax', 'ay', 'az']


def timing_report(stamps_ns, target_fps=30.0, min_duration_s=30.0, max_gap_ms=100.0, max_drop_fraction=.01):
    problems = []
    intervals = np.diff(np.asarray(stamps_ns, np.int64)) / 1e6
    median = float(np.median(intervals))
    dropped = intervals > 1.5 * median
    missing = int(np.sum(np.maximum(np.round(intervals[dropped] / median) - 1, 1)))
    duration = float((stamps_ns[-1] - stamps_ns[0]) / 1e9)
    report = dict(pairs=len(stamps_ns), duration_s=duration, fps_median=1000 / median,
                  interval_ms_median=median, interval_ms_p99=float(np.percentile(intervals, 99)),
                  longest_gap_ms=float(intervals.max()), intervals_with_drops=int(dropped.sum()),
                  drop_fraction=float(dropped.mean()), estimated_missing_frames=missing)
    if report['fps_median'] < .9 * target_fps:
        problems.append(f'Frame rate is {report["fps_median"]:.1f} fps; record at {target_fps:.0f} fps '
                        '(fast turns lose tracking at low rates).')
    if report['drop_fraction'] > max_drop_fraction or report['longest_gap_ms'] > max_gap_ms:
        problems.append(f'{report["intervals_with_drops"]} intervals ({100 * report["drop_fraction"]:.1f}%) have '
                        f'dropped frames (~{missing} frames missing, longest gap {report["longest_gap_ms"]:.0f} ms). '
                        'Write frames to disk in a separate thread/queue, use a faster disk or lighter PNG '
                        'compression, and close other programs on the Jetson.')
    if duration < min_duration_s:
        problems.append(f'Only {duration:.0f} s recorded; walk at least {min_duration_s:.0f} s.')
    return report, problems


def image_report(pairs, stride=10, dark=60.0, blur_ratio=.35):
    problems, warnings = [], []
    brightness, saturation, sharpness = [], [], []
    for _, left_path, right_path in pairs[::stride]:
        images = [cv2.imread(str(p), 0) for p in (left_path, right_path)]
        if any(image is None for image in images):
            problems.append(f'Unreadable image near {left_path.name}.')
            continue
        brightness.append([float(image.mean()) for image in images])
        saturation.append(float(np.mean(images[0] >= 250)))
        sharpness.append(float(cv2.Laplacian(images[0], cv2.CV_64F).var()))
    brightness, sharpness = np.array(brightness), np.array(sharpness)
    ratio = brightness[:, 1] / np.maximum(brightness[:, 0], 1)
    blurred = sharpness < blur_ratio * np.median(sharpness)
    report = dict(sampled=len(sharpness), brightness_left_median=float(np.median(brightness[:, 0])),
                  brightness_right_median=float(np.median(brightness[:, 1])),
                  dark_frame_fraction=float(np.mean(brightness[:, 0] < .66 * dark)),
                  right_to_left_brightness_median=float(np.median(ratio)),
                  saturated_pixel_fraction_median=float(np.median(saturation)),
                  blur_spike_fraction=float(blurred.mean()))
    if report['brightness_left_median'] < dark:
        problems.append(f'Images are dark (median brightness {report["brightness_left_median"]:.0f}/255; '
                        f'want >= {dark:.0f}). Add light; raise gain rather than exposure time when walking.')
    if not .8 <= report['right_to_left_brightness_median'] <= 1.25:
        warnings.append(f'Right camera is {report["right_to_left_brightness_median"]:.2f}x as bright as left; '
                        'use the same fixed exposure and gain on both cameras.')
    if report['saturated_pixel_fraction_median'] > .05:
        warnings.append('More than 5% of pixels are saturated in a typical frame; lower exposure or gain.')
    if report['blur_spike_fraction'] > .10:
        warnings.append(f'{100 * report["blur_spike_fraction"]:.0f}% of sampled frames are much blurrier than '
                        'usual (fast turns or long exposure); turn slowly and add light.')
    return report, problems, warnings


def imu_report(root, start_ns, end_ns, min_rate_hz=200.0, max_gap_ms=20.0):
    root = Path(root)
    path = root / 'imu.csv'
    if not path.is_file():
        if (root / 'quaternion.csv').is_file():
            return dict(source='quaternion.csv only'), [
                'Only orientation quaternions (quaternion.csv). Stereo-inertial SLAM needs raw gyro + '
                'accelerometer: write imu.csv with timestamp_ns,gx,gy,gz,ax,ay,az (rad/s, m/s^2).'], []
        return dict(source=None), ['No IMU file. Write imu.csv with timestamp_ns,gx,gy,gz,ax,ay,az '
                                   '(rad/s, m/s^2) on the same clock as timestamps.csv.'], []
    with path.open(newline='') as stream:
        reader = csv.reader(stream)
        header = [h.strip() for h in next(reader)]
        if header[:7] != IMU_COLUMNS:
            return dict(source='imu.csv', header=header), [
                f'imu.csv header is {header}; expected {",".join(IMU_COLUMNS)}.'], []
        rows = np.array([[float(v) for v in row[:7]] for row in reader if row])
    problems, warnings = [], []
    stamps = rows[:, 0].astype(np.int64)
    if len(stamps) < 10 or np.any(np.diff(stamps) <= 0):
        return dict(source='imu.csv', samples=len(stamps)), ['IMU timestamps are missing or not increasing.'], []
    intervals = np.diff(stamps) / 1e6
    gyro, accel = rows[:, 1:4], rows[:, 4:7]
    accel_norm = np.linalg.norm(accel, axis=1)
    first = stamps < stamps[0] + 2e9
    report = dict(source='imu.csv', samples=len(stamps), rate_hz_median=float(1000 / np.median(intervals)),
                  longest_gap_ms=float(intervals.max()), starts_before_video_s=float((start_ns - stamps[0]) / 1e9),
                  ends_after_video_s=float((stamps[-1] - end_ns) / 1e9),
                  accel_norm_median=float(np.median(accel_norm)),
                  gyro_norm_p99=float(np.percentile(np.linalg.norm(gyro, axis=1), 99)),
                  accel_std_first_2s=float(accel_norm[first].std()))
    if report['rate_hz_median'] < min_rate_hz:
        problems.append(f'IMU rate is {report["rate_hz_median"]:.0f} Hz; log at >= {min_rate_hz:.0f} Hz.')
    if report['longest_gap_ms'] > max_gap_ms:
        problems.append(f'IMU has a {report["longest_gap_ms"]:.0f} ms gap; read the IMU in its own thread.')
    if report['starts_before_video_s'] < 0 or report['ends_after_video_s'] < 0:
        problems.append('IMU does not cover the whole video (start it before the cameras and stop it after). '
                        'If the offsets are hours, the IMU and camera clocks differ.')
    if not 9.0 <= report['accel_norm_median'] <= 10.6:
        unit = ' (looks like g; multiply by 9.81)' if .9 <= report['accel_norm_median'] <= 1.1 else ''
        problems.append(f'Accelerometer magnitude median is {report["accel_norm_median"]:.2f}; expected ~9.81 m/s^2{unit}.')
    if report['gyro_norm_p99'] > 20:
        problems.append(f'Gyro p99 magnitude is {report["gyro_norm_p99"]:.0f}; that looks like deg/s, use rad/s.')
    if report['accel_std_first_2s'] > .15:
        warnings.append('The rig was not held still for the first 2 s; hold it still 2-3 s at start and end.')
    return report, problems, warnings


def _features(image, orb, clahe):
    return orb.detectAndCompute(clahe.apply(image), None)


def loop_report(pairs, seconds=3.0, step=5, min_inliers=60):
    """Best ORB + fundamental-matrix inlier count between the first and last `seconds` of left images."""
    start, end = pairs[0][0], pairs[-1][0]
    first = [p for p in pairs if p[0] - start <= seconds * 1e9][::step]
    last = [p for p in pairs if end - p[0] <= seconds * 1e9 and p[0] - start > seconds * 1e9][::step]
    orb, clahe = cv2.ORB_create(1500), cv2.createCLAHE(2.0, (8, 8))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    early = [_features(cv2.imread(str(p[1]), 0), orb, clahe) for p in first]
    late = [_features(cv2.imread(str(p[1]), 0), orb, clahe) for p in last]
    best = 0
    for keypoints_a, descriptors_a in early:
        for keypoints_b, descriptors_b in late:
            if descriptors_a is None or descriptors_b is None or len(keypoints_a) < 8 or len(keypoints_b) < 8:
                continue
            good = [m for m, n in (pair for pair in matcher.knnMatch(descriptors_a, descriptors_b, k=2)
                                   if len(pair) == 2) if m.distance < .8 * n.distance]
            if len(good) < 8:
                continue
            a = np.float32([keypoints_a[m.queryIdx].pt for m in good])
            b = np.float32([keypoints_b[m.trainIdx].pt for m in good])
            _, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.0, .999)
            best = max(best, int(mask.sum()) if mask is not None else 0)
    report = dict(best_start_end_inliers=best, threshold=min_inliers)
    problems = [] if best >= min_inliers else [
        f'The end does not look like the start ({best} verified matches, want >= {min_inliers}). Finish at the '
        'taped start mark, facing the same way, so loop closure can correct drift.']
    return report, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--target-fps', type=float, default=30.0)
    parser.add_argument('--min-duration-s', type=float, default=30.0)
    parser.add_argument('--no-imu', action='store_true', help='Do not require raw IMU (vision-only recording)')
    parser.add_argument('--no-loop', action='store_true', help='Do not require returning to the start')
    parser.add_argument('--output')
    args = parser.parse_args()
    pairs, missing = read_stereo_export(args.data_root)
    stamps = [p[0] for p in pairs]
    report, problems, warnings = {}, [], []
    if missing:
        problems.append(f'{missing} pairs listed in timestamps.csv have no image files.')
    report['timing'], found = timing_report(stamps, args.target_fps, args.min_duration_s)
    problems += found
    report['images'], found, warned = image_report(pairs)
    problems, warnings = problems + found, warnings + warned
    report['imu'], found, warned = imu_report(args.data_root, stamps[0], stamps[-1])
    (warnings if args.no_imu else problems).extend(found)
    warnings += warned
    report['loop'], found = loop_report(pairs)
    (warnings if args.no_loop else problems).extend(found)
    report.update(recording=str(Path(args.data_root).expanduser().resolve()), missing_pairs=missing,
                  verdict='GO' if not problems else 'RESHOOT', problems=problems, warnings=warnings)
    timing = report['timing']
    print(f'Verdict: {report["verdict"]}  ({timing["pairs"]} pairs, {timing["duration_s"]:.0f} s, '
          f'{timing["fps_median"]:.1f} fps)')
    for problem in problems:
        print(' -', problem)
    for warning in warnings:
        print(' (warning)', warning)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
