"""Run the separate C++ ORB-SLAM3 (stereo, no IMU) on a stereo_export recording.

    tools/orbslam3/build.sh      # once
    python3 src/run_orbslam3_export.py --data-root "/Users/kyuwonhwang/Downloads/stereo_export 3" \
        --calibration-dir results/stereo_export_3_refined --output results/stereo_export_3_orbslam3

This is ORB-SLAM3, not the Python pipeline. Both use the same rectification: the images
are rectified here with the given model (and CLAHE-equalised unless --no-clahe) and
ORB-SLAM3 gets them as an already rectified pair with the model's focal length and
baseline. On this rig P_rect_right[0,3] > 0 (the "right" stream camera sits on the left),
so the right stream is ORB-SLAM3's camera 1 and disparity is positive.

Only frames whose logged tracking state is OK are kept. RECENTLY_LOST frames carry a
motion-model prediction and lost frames repeat the previous pose, so both are dropped.
Every map of ORB-SLAM3's atlas becomes one segment (ordered by first frame); maps that
ORB-SLAM3 did not merge have unrelated origins, exactly like the Python VO segments, so
run_loop_closure.py can join them with verified loops and relocalized frames. Poses are
converted to the rectified LEFT-stream camera (the Python pipeline's convention) and
written as <output>/segment_NNN/ (frame_ids.txt, estimated_poses.txt: T_world_left as 3x4
rows). No ground truth: accuracy is not measured.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from dense_depth import shift_right_image
from export_session import ExportPlaybackSession

ROOT = Path(__file__).resolve().parents[1]
# Installed ORB-SLAM3 (moved from /private/tmp on 2026-11-01); override with $ORB_SLAM3_DIR.
ORBSLAM3_DIR = Path(os.environ.get('ORB_SLAM3_DIR', Path.home() / 'opt/orbslam3/ORB_SLAM3'))
STATES = {-1: 'system_not_ready', 0: 'no_images_yet', 1: 'not_initialized', 2: 'ok', 3: 'recently_lost',
          4: 'lost', 5: 'ok_klt'}


def settings_yaml(intrinsic, baseline_m, fps, th_depth, features, fast=(20, 7)):
    fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
    return f"""%YAML:1.0
File.version: "1.0"
Camera.type: "Rectified"
# Already rectified with the project's model (no distortion, shared intrinsics).
Camera1.fx: {fx:.6f}
Camera1.fy: {fy:.6f}
Camera1.cx: {cx:.6f}
Camera1.cy: {cy:.6f}
Stereo.b: {baseline_m:.6f}
Stereo.ThDepth: {th_depth:.1f}
Camera.width: {{width}}
Camera.height: {{height}}
Camera.fps: {fps}
Camera.RGB: 0
ORBextractor.nFeatures: {features}
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: {fast[0]}
ORBextractor.minThFAST: {fast[1]}
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""


def camera1_to_left(projection_right):
    """T_cam1_left: pose of the rectified left-stream camera in ORB-SLAM3's camera 1.

    Rectified frames differ by a pure x translation, X_right = X_left + (Tx, 0, 0) with
    Tx = P_right[0,3] / f. If Tx > 0 camera 1 is the right stream and the left camera's
    centre sits at x = +Tx in it; otherwise camera 1 is the left stream itself.
    """
    tx = projection_right[0, 3] / projection_right[0, 0]
    transform = np.eye(4)
    if tx > 0:
        transform[0, 3] = tx
    return transform


def write_sequence(session, folder, clahe, disparity_offset_px=0.0):
    swap = session.pr[0, 3] > 0
    equalise = cv2.createCLAHE(2.0, (8, 8)) if clahe else None
    for side in ('image_0', 'image_1'):
        (folder / side).mkdir(parents=True, exist_ok=True)
    first = session.pairs[0][0]
    times = []
    for i, (stamp, _, _) in enumerate(session.pairs):
        left, right = session.read_pair(i)
        right = shift_right_image(right, disparity_offset_px)
        if equalise is not None:
            left, right = equalise.apply(left), equalise.apply(right)
        first_image, second_image = (right, left) if swap else (left, right)
        for side, image in (('image_0', first_image), ('image_1', second_image)):
            if not cv2.imwrite(str(folder / side / f'{i:06d}.png'), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise RuntimeError(f'Cannot write {folder / side}')
        times.append((stamp - first) / 1e9)
        if i % 500 == 0:
            print(f'Rectified {i}/{len(session.pairs)}', flush=True)
    (folder / 'times.txt').write_text(''.join(f'{t:.6f}\n' for t in times))
    return np.array(times)


def quaternion_pose(row):
    x, y, z, w = row[3:7]
    pose = np.eye(4)
    pose[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    pose[:3, 3] = row[:3]
    return pose


def read_trajectory(path, times, tolerance_s=1e-3):
    """{frame index: T_world_cam1} from an EuRoC file; rows are matched to frames by time."""
    poses = {}
    if not path.exists() or not path.stat().st_size:
        return poses
    for row in np.loadtxt(path, ndmin=2):
        index = int(np.argmin(np.abs(times - row[0] / 1e9)))
        if abs(times[index] - row[0] / 1e9) <= tolerance_s and index not in poses:
            poses[index] = quaternion_pose(row[1:])
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--confirm-camera-setup', action='store_true')
    parser.add_argument('--no-clahe', action='store_true', help='Feed rectified images without CLAHE')
    parser.add_argument('--disparity-offset-px', type=float, default=0.0,
                        help='Experimental: remove a measured constant disparity offset c (d = c + d_true, '
                             'see check_disparity_offset.py). Default 0 = model as calibrated.')
    parser.add_argument('--features', type=int, default=1500)
    parser.add_argument('--fast', type=int, nargs=2, default=(20, 7), metavar=('INITIAL', 'MINIMUM'),
                        help='ORB-SLAM3 FAST thresholds (its defaults 20 7)')
    parser.add_argument('--th-depth', type=float,
                        help='ORB-SLAM3 close-point threshold in baselines. Default fx / 10: points with '
                             '>= 10 px disparity count as close (the same limit build_global_map.py uses)')
    parser.add_argument('--binary', default=str(ROOT / 'tools/orbslam3/bin/stereo_export_slam'))
    parser.add_argument('--vocabulary', default=str(ORBSLAM3_DIR / 'Vocabulary/ORBvoc.txt'))
    parser.add_argument('--work-dir', help='Keep the rectified sequence here (default: temporary, deleted)')
    args = parser.parse_args()
    for path in (args.binary, args.vocabulary):
        if not Path(path).exists():
            raise SystemExit(f'Missing {path} (build with tools/orbslam3/build.sh)')
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    confirm_camera_setup=args.confirm_camera_setup)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    work = Path(args.work_dir).resolve() if args.work_dir else Path(tempfile.mkdtemp(prefix='orbslam3_seq_'))
    try:
        times = write_sequence(session, work, not args.no_clahe, args.disparity_offset_px)
        fps = int(round(1 / np.median(np.diff(times))))
        baseline = abs(session.pr[0, 3] / session.pr[0, 0])
        if args.th_depth is None:
            args.th_depth = round(float(session.intrinsic[0, 0]) / 10.0, 1)
        yaml = settings_yaml(session.intrinsic, baseline, fps, args.th_depth, args.features, args.fast)
        (output / 'orbslam3_settings.yaml').write_text(
            yaml.replace('{width}', str(session.size[0])).replace('{height}', str(session.size[1])))
        with (output / 'orbslam3.log').open('w') as log:
            result = subprocess.run([args.binary, args.vocabulary, str(output / 'orbslam3_settings.yaml'),
                                     str(work), str(output)], stdout=log, stderr=subprocess.STDOUT, cwd=output)
    finally:
        if not args.work_dir:
            shutil.rmtree(work, ignore_errors=True)

    log_text = (output / 'orbslam3.log').read_text(errors='replace')
    if result.returncode and 'All maps saved' not in log_text:
        raise SystemExit(f'ORB-SLAM3 exited with {result.returncode}; see {output / "orbslam3.log"}')
    frame_log = np.genfromtxt(output / 'frame_log.csv', delimiter=',', names=True)
    states = frame_log['state'].astype(int)
    to_left = camera1_to_left(session.pr)
    for old in output.glob('segment_*'):
        shutil.rmtree(old)
    maps, taken = [], set()
    for path in output.glob('map_*_frames.txt'):
        map_id = int(path.name.split('_')[1])
        poses = read_trajectory(path, times)
        kept = sorted(i for i in poses if states[i] == 2 and i not in taken)
        taken.update(kept)
        if kept:
            maps.append(dict(map_id=map_id, frames=kept, poses=[poses[i] @ to_left for i in kept],
                             keyframes=len(read_trajectory(output / f'map_{map_id}_keyframes.txt', times))))
    maps.sort(key=lambda m: m['frames'][0])
    segments = []
    for number, entry in enumerate(maps, 1):
        folder = output / f'segment_{number:03d}'
        folder.mkdir()
        kept, poses = np.array(entry['frames']), np.array(entry['poses'])
        np.savetxt(folder / 'frame_ids.txt', [int(session.pairs[i][1].stem) for i in kept], fmt='%d')
        np.savetxt(folder / 'estimated_poses.txt', poses[:, :3].reshape(len(poses), 12), fmt='%.9f')
        steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        contiguous = np.diff(kept) == 1
        segments.append(dict(segment=number, orbslam3_map=entry['map_id'], keyframes=entry['keyframes'],
                             frames_ok=len(kept), first_frame=int(session.pairs[kept[0]][1].stem),
                             last_frame=int(session.pairs[kept[-1]][1].stem),
                             path_length_m_unvalidated=float(steps[contiguous].sum()),
                             median_speed_m_per_s_unvalidated=float(np.median(
                                 steps[contiguous] / np.diff(times[kept])[contiguous])) if contiguous.any() else None))
    summary = dict(
        system='ORB-SLAM3 C++ (stereo, no IMU), not the Python pipeline',
        recording=str(session.root), calibration=str(Path(args.calibration_dir).resolve()),
        clahe=not args.no_clahe, disparity_offset_px=args.disparity_offset_px, features=args.features,
        fast=list(args.fast), th_depth=args.th_depth, fps_setting=fps, baseline_m=baseline,
        camera1_stream='right' if session.pr[0, 3] > 0 else 'left', exit_code=result.returncode,
        frames=len(times), tracking_states={STATES.get(s, str(s)): int((states == s).sum()) for s in np.unique(states)},
        maps=len(maps), frames_kept_ok=len(taken), kept_fraction=len(taken) / len(times),
        largest_segment_frames=max((s['frames_ok'] for s in segments), default=0), segments=segments,
        ground_truth_available=False,
        note='One segment per ORB-SLAM3 map (own origin each); only frames logged OK. Poses of the '
             'rectified left-stream camera; accuracy not measured.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'segments'}, indent=2))


if __name__ == '__main__':
    main()
