"""This project's stereo VO with local map + windowed bundle adjustment on a stereo_export recording.

    python3 src/run_stereo_export_vo_ba.py --data-root "/Users/kyuwonhwang/Downloads/stereo_export 3" \
        --calibration-dir results/stereo_export_3_refined --output results/stereo_export_3_vo_ba

Images are rectified with the given model (ExportPlaybackSession.read_pair). The rig's
signed f*b = -P_right[0,3] is negative (mirrored rig), which ba_odometry handles without
abs(). Low-light settings follow the earlier ORB fix: CLAHE and FAST threshold 10.

When tracking is lost (ba_odometry.TrackingLost), the current segment ends and a new one
starts at the next frame with enough stereo points: segments have unrelated origins and
nothing is bridged or invented. Output: segment_NNN/ (frame_ids.txt, estimated_poses.txt =
T_world_left as 3x4 rows), summary.json, frame_metrics.csv, the same layout as
run_stereo_export_vo.py --recovery, so run_loop_closure.py and build_global_map.py read it.
No ground truth: lengths are in calibrated units and unvalidated.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from ba_odometry import StereoBAOdometry, TrackingLost
from export_session import ExportPlaybackSession


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--confirm-camera-setup', action='store_true')
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--features', type=int, default=3000)
    parser.add_argument('--max-depth', type=float, default=20.0,
                        help='Stereo depth limit in calibrated metres (20 m = 4.1 px disparity on this rig)')
    parser.add_argument('--min-init-points', type=int, default=40)
    args = parser.parse_args()
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    confirm_camera_setup=args.confirm_camera_setup)
    focal_baseline = -float(session.pr[0, 3])

    def fresh():
        return StereoBAOdometry(session.intrinsic, focal_baseline, session.size, window=args.window,
                                features=args.features, new_points=400, depth_range=(.3, args.max_depth),
                                clahe=True, fast_threshold=10, min_init_points=args.min_init_points)

    odometry, segments, rows, started = fresh(), [], [], time.time()

    def close():
        if len(odometry.frames) >= 2:
            segments.append([(f, odometry.poses[f]) for f in odometry.frames])

    for index in range(len(session.pairs)):
        left, right = session.read_pair(index)
        tick = time.time()
        row = dict(index=index, source_frame_id=int(session.pairs[index][1].stem))
        try:
            _, info = odometry.process(index, left, right)
            row.update(info, segment=len(segments) + 1, tracked=True)
        except TrackingLost as error:
            row.update(tracked=False, reason=str(error))
            if odometry.frames:  # this frame broke a running segment: end it, try to restart here
                close()
                odometry = fresh()
                try:
                    _, info = odometry.process(index, left, right)
                    row.update(info, segment=len(segments) + 1, tracked=True,
                               reason=f'{error}; new segment started')
                except TrackingLost as again:
                    row['reason'] = str(again)
        row['compute_ms'] = 1000 * (time.time() - tick)
        rows.append(row)
        if index % 200 == 0:
            print(f'pair {index}/{len(session.pairs)}  segments {len(segments) + bool(odometry.frames)}  '
                  f'{row["compute_ms"]:.0f} ms', flush=True)
    close()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for old in output.glob('segment_*'):
        for item in old.iterdir():
            item.unlink()
        old.rmdir()
    timestamps = np.array([p[0] for p in session.pairs]) / 1e9
    described = []
    for number, segment in enumerate(segments, 1):
        folder = output / f'segment_{number:03d}'
        folder.mkdir()
        indices = [i for i, _ in segment]
        poses = np.array([p for _, p in segment])
        np.savetxt(folder / 'frame_ids.txt', [int(session.pairs[i][1].stem) for i in indices], fmt='%d')
        np.savetxt(folder / 'estimated_poses.txt', poses[:, :3].reshape(len(poses), 12), fmt='%.9f')
        steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        speeds = steps / np.maximum(np.diff(timestamps[indices]), 1e-6)
        described.append(dict(segment=number, first_frame=int(session.pairs[indices[0]][1].stem),
                              last_frame=int(session.pairs[indices[-1]][1].stem), posed_frames=len(indices),
                              path_length_m=float(steps.sum()), median_speed_m_per_s=float(np.median(speeds))))
    names = sorted({key for row in rows for key in row})
    with (output / 'frame_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    lengths = sorted((d['posed_frames'] for d in described), reverse=True)
    summary = dict(system="this project's stereo VO with local map + windowed bundle adjustment",
                   recording=str(session.root), calibration=str(Path(args.calibration_dir).resolve()),
                   focal_baseline_px_m=focal_baseline, window=args.window, features=args.features,
                   max_depth_m=args.max_depth, processed_frames=len(rows),
                   posed_frames=sum(lengths), segments=len(described), longest_segments=lengths[:10],
                   seconds=time.time() - started, median_compute_ms=float(np.median([r['compute_ms'] for r in rows])),
                   segment_details=described, ground_truth_available=False,
                   note='Segments have unrelated origins; no pose is bridged across a tracking loss.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'segment_details'}, indent=2))


if __name__ == '__main__':
    main()
