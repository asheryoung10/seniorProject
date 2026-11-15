"""Experimental own-camera VO only. Accuracy is unmeasured without ground truth."""

import argparse
import json
from pathlib import Path

import numpy as np

from export_session import ExportPlaybackSession
from sparse_map import SparsePointMap


def run_with_recovery(session, args, output):
    """One output folder per segment; segments have unrelated origins and are never merged."""
    segments, records = {}, []

    def take(packet):
        state = packet['tracking_state']
        records.append(dict(source_frame_id=packet['source_frame_id'], timestamp=packet['timestamp'],
                            segment=packet['segment'] if packet['pose'] is not None else None,
                            tracking_state=state, compute_ms=packet['compute_ms'], inliers=packet['inliers'],
                            correspondences=packet['correspondences'], reprojection=packet['reprojection']))
        if packet['pose'] is None:
            return
        segment = segments.setdefault(packet['segment'], dict(poses=[], ids=[], states=[], dense=SparsePointMap(
            voxel_size=args.dense_voxel_m, max_points=5_000_000) if args.dense_depth else None))
        segment['poses'].append(packet['pose'])
        segment['ids'].append(packet['source_frame_id'])
        segment['states'].append(state)
        if segment['dense'] is not None:
            segment['dense'].add(packet['dense_points_world'], packet['dense_intensities'])

    take(session.packet())
    while session.index < session.end:
        take(session.step())
        if len(records) % 100 == 0:
            print(f'Processed {len(records)}/{session.end - session.start + 1} pairs, '
                  f'{len(segments)} segments', flush=True)
    summary = []
    for number, segment in segments.items():
        folder = output / f'segment_{number:03d}'
        folder.mkdir(parents=True, exist_ok=True)
        np.savetxt(folder / 'estimated_poses.txt', np.asarray(segment['poses'])[:, :3, :].reshape(-1, 12))
        np.savetxt(folder / 'frame_ids.txt', segment['ids'], fmt='%d')
        if segment['dense'] is not None:
            segment['dense'].export_ply(folder / 'dense_map.ply')
        positions = np.asarray(segment['poses'])[:, :3, 3]
        summary.append(dict(segment=number, first_frame=segment['ids'][0], last_frame=segment['ids'][-1],
                            posed_frames=len(segment['ids']), bridged_frames=segment['states'].count('bridged'),
                            path_length_m=float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))),
                            dense_points=None if segment['dense'] is None else len(segment['dense'].voxels)))
    return summary, records


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='/Users/kyuwonhwang/Downloads/stereo_export')
    parser.add_argument('--calibration-dir', default=str(project / 'results' / 'ov9281_calibration'))
    parser.add_argument('--frames', type=int, default=None)
    parser.add_argument('--output', default=str(project / 'results' / 'stereo_export_vo'))
    parser.add_argument('--start', type=int, default=0, help='Index among available pairs, not source filename')
    parser.add_argument('--confirm-camera-setup', action='store_true')
    parser.add_argument('--dense-depth', action='store_true',
                        help='Also accumulate SGBM depth-map points and write dense_map.ply')
    parser.add_argument('--dense-voxel-m', type=float, default=.03)
    parser.add_argument('--recovery', action='store_true',
                        help='Bridge failed frames from keyframes; start numbered, unconnected segments '
                             'after --max-gap frames without a pose. Writes segment_NNN/ folders.')
    parser.add_argument('--max-gap', type=int, default=15)
    parser.add_argument('--front-end', choices=['klt', 'orb'], default=None,
                        help='Default: klt with --recovery, otherwise the original orb pipeline')
    parser.add_argument('--max-depth', type=float, default=10.0, help='KLT stereo depth limit in meters')
    parser.add_argument('--no-local-map', action='store_true', help='Recovery without local-map fallback')
    args = parser.parse_args()
    front_end = args.front_end or ('klt' if args.recovery else 'orb')
    session = ExportPlaybackSession(args.data_root, args.calibration_dir, start=args.start, frames=args.frames,
                                    confirm_camera_setup=args.confirm_camera_setup, dense_depth=args.dense_depth,
                                    recovery=args.recovery, max_gap=args.max_gap, front_end=front_end,
                                    max_depth_m=args.max_depth, local_map=args.recovery and not args.no_local_map)
    if args.recovery:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        segments, records = run_with_recovery(session, args, output)
        posed = sum(s['posed_frames'] for s in segments)
        report = dict(source=str(Path(args.data_root).resolve()), ground_truth_available=False,
                      accuracy='not_measured', mode='recovery', max_gap=args.max_gap,
                      front_end=front_end, max_depth_m=args.max_depth,
                      local_map=args.recovery and not args.no_local_map,
                      processed_frames=len(records), posed_frames=posed,
                      frames_without_pose=len(records) - posed, segments=segments,
                      segment_note='Each segment starts at its own origin (identity pose). Segments are '
                                   'not connected; joining them needs relocalization or loop closure.',
                      start_index=args.start, dense_voxel_m=args.dense_voxel_m if args.dense_depth else None,
                      records=records)
        (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: v for k, v in report.items() if k not in ['records', 'segments']}, indent=2))
        print('Largest segments:', json.dumps(sorted(segments, key=lambda s: -s['posed_frames'])[:5], indent=1))
        return 0
    dense_map = SparsePointMap(voxel_size=args.dense_voxel_m, max_points=5_000_000) if args.dense_depth else None
    poses, ids, records = [np.eye(4)], [session.packet()['source_frame_id']], []
    status, reason = 'complete', None
    while session.index < session.end:
        try:
            packet = session.step()
        except (RuntimeError, ValueError) as error:
            status, reason = 'tracking_failed', str(error)
            break
        poses.append(packet['pose'])
        if dense_map is not None:
            dense_map.add(packet['dense_points_world'], packet['dense_intensities'])
        ids.append(packet['source_frame_id'])
        records.append({key: packet[key] for key in ['source_frame_id', 'timestamp', 'compute_ms', 'inliers', 'correspondences', 'reprojection']})
        if len(poses) % 100 == 0:
            print(f'Processed {len(poses)}/{session.end+1} own-camera pairs', flush=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / 'estimated_poses.txt', np.asarray(poses)[:, :3, :].reshape(-1, 12))
    if dense_map is not None:
        dense_map.export_ply(output / 'dense_map.ply')
    report = dict(source=str(Path(args.data_root).resolve()), ground_truth_available=False,
                  accuracy='not_measured', status=status, failure=reason,
                  available_pairs=len(session.pairs), estimated_frames=len(poses), frame_ids=ids,
                  missing_csv_pairs=session.missing, start_index=args.start,
                  dense_points=None if dense_map is None else len(dense_map.voxels),
                  dense_voxel_m=args.dense_voxel_m if dense_map is not None else None,
                  notice='Experimental VO on a calibration recording; accumulated displacement is not verified travel distance.',
                  records=records)
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ['records', 'frame_ids']}, indent=2))
    return 0 if status == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
