"""One command from a recording folder to a height-coloured 3D map in a viewer window.

    python3 src/make_map.py --data-root "/Users/kyuwonhwang/Downloads/stereo_export 3"
    python3 src/make_map.py --data-root "/Users/kyuwonhwang/Downloads/Capstone Project Data" --sequence 00

By default every step is this project's own Python code. ORB-SLAM3 (external C++,
Campos et al., IEEE T-RO 2021) runs only when asked for, as a comparison baseline:
--tracker orbslam3 for recordings, --poses orbslam3 for KITTI.

Own recordings (left/, right/, timestamps.csv) run these steps, each an existing script:
  1. check_slam_capture.py   frame drops, darkness, start/end revisit (information only)
  2. run_stereo_export_vo_ba.py   this project's stereo VO with windowed bundle adjustment,
                             one segment per tracked piece (--tracker klt: the earlier KLT VO,
                             run_stereo_export_vo.py --recovery; --tracker orbslam3: ORB-SLAM3)
  3. run_loop_closure.py     joins segments where loops / relocalized frames verify
  4. build_global_map.py     map of the largest connected component
  5. view_global_map.py      viewer window (skip with --no-view)
The calibration is the one in results/ whose recording_root is this folder (a scene-refined
model wins if there are several); for any other recording pass --calibration-dir, plus
--confirm-camera-setup if that model was made for another recording of the same rig.

A KITTI folder (with sequences/NN/image_0, image_1) runs run_kitti_vo_ba.py (stereo VO with
local map + windowed bundle adjustment; reused from results/kittiNN_vo_ba/ when present),
run_kitti_loop_closure.py (scores the trajectory against ground truth) and build_kitti_map.py. --poses orbslam3 maps with
ORB-SLAM3 poses instead (reused from results/orbslam3_kittiNN/ or computed with stereo_kitti),
--poses ground-truth with KITTI ground truth, or give any KITTI-format pose file.

Outputs go to results/<folder>_map_<pipeline>/ (own_ba, own_klt, orbslam3, ground_truth, ...;
or --output), so runs of different trackers never share a folder; make_map_summary.json
lists what ran.
Quality depends on the recording: with tracking breaks, only the largest piece is mapped.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from dataset import KittiDataset
from run_orbslam3_export import ORBSLAM3_DIR

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'


def run(script, *arguments, cwd=None):
    command = [sys.executable, str(SRC / script), *map(str, arguments)]
    print(f'\n=== {script} ===', flush=True)
    result = subprocess.run(command, cwd=cwd)
    if result.returncode:
        raise SystemExit(f'{script} failed (exit {result.returncode}); see the output above.')


def find_calibration(data_root, results=ROOT / 'results'):
    """The calibration folder in results/ made for this recording; scene-refined preferred."""
    data_root = Path(data_root).expanduser().resolve()
    matches = []
    for path in sorted(results.glob('*/stereo_calibration.json')):
        recorded = json.loads(path.read_text()).get('recording_root')
        if recorded and Path(recorded).expanduser().resolve() == data_root:
            matches.append(path.parent)
    refined = [m for m in matches if (m / 'refinement_report.json').exists()]
    if len(matches) == 1 or len(refined) == 1:
        return (refined or matches)[0], matches
    if not matches:
        raise SystemExit(f'No calibration in {results} names {data_root} as its recording. Pass '
                         '--calibration-dir (and --confirm-camera-setup if it was made for another '
                         'recording of the same, unchanged rig).')
    raise SystemExit('Several calibrations name this recording: ' + ', '.join(m.name for m in matches)
                     + '. Choose one with --calibration-dir.')


def orbslam3_available():
    needed = [ROOT / 'tools/orbslam3/bin/stereo_export_slam', ORBSLAM3_DIR / 'Vocabulary/ORBvoc.txt',
              ORBSLAM3_DIR / 'lib/libORB_SLAM3.dylib']
    return [p for p in needed if not p.exists()]


def pipeline_name(kitti, tracker='ba', poses='python'):
    """Folder suffix naming what made the poses, so runs of different trackers never share a folder."""
    if kitti:
        return {'python': 'own_ba', 'orbslam3': 'orbslam3', 'ground-truth': 'ground_truth'}.get(
            poses, 'poses_' + Path(poses).stem)
    return {'ba': 'own_ba', 'klt': 'own_klt', 'orbslam3': 'orbslam3'}[tracker]


def default_output(data_root, sequence=None, pipeline='own_ba'):
    name = Path(data_root).expanduser().resolve().name if sequence is None else f'kitti{sequence}'
    clean = lambda text: re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('_')
    return ROOT / 'results' / f'{clean(name)}_map_{clean(pipeline)}'


def kitti_settings(sequence):
    number = int(sequence)
    name = 'KITTI00-02.yaml' if number <= 2 else 'KITTI03.yaml' if number == 3 else 'KITTI04-12.yaml'
    if number > 12:
        raise SystemExit(f'No ORB-SLAM3 KITTI settings for sequence {sequence}; pass --poses.')
    return ORBSLAM3_DIR / 'Examples/Stereo' / name


def make_own_recording_map(args, output):
    calibration, candidates = ((Path(args.calibration_dir), []) if args.calibration_dir
                               else find_calibration(args.data_root))
    print(f'Calibration: {calibration}' + (f' (candidates: {", ".join(c.name for c in candidates)})'
                                           if len(candidates) > 1 else ''), flush=True)
    common = ['--data-root', args.data_root, '--calibration-dir', calibration]
    if args.confirm_camera_setup:
        common.append('--confirm-camera-setup')
    output.mkdir(parents=True, exist_ok=True)
    if not args.skip_check:
        run('check_slam_capture.py', '--data-root', args.data_root, '--no-imu', '--no-loop',
            '--output', output / 'capture_check.json')
    tracker = args.tracker
    if tracker == 'orbslam3' and orbslam3_available():
        raise SystemExit('ORB-SLAM3 is missing: ' + ', '.join(map(str, orbslam3_available())) +
                         '. Rebuild it (tools/orbslam3/build.sh) or use the default Python VO.')
    if tracker == 'orbslam3':
        run('run_orbslam3_export.py', *common, '--output', output)
    else:
        if tracker == 'ba':
            run('run_stereo_export_vo_ba.py', *common, '--output', output)
        else:
            run('run_stereo_export_vo.py', *common, '--recovery', '--output', output)
    run('run_loop_closure.py', *common, '--vo-dir', output)
    run('build_global_map.py', *common, '--poses-dir', output)
    loops = json.loads((output / 'loop_closure/summary.json').read_text())
    built = json.loads((output / 'global_map/summary.json').read_text())
    return dict(kind='own recording', calibration=str(calibration.resolve()),
                tracker={'orbslam3': 'ORB-SLAM3 (external, comparison baseline)',
                         'ba': "this project's VO + windowed BA",
                         'klt': "this project's KLT VO"}[tracker],
                frames=loops['total_frames'], frames_posed=loops['posed_frames_total'],
                components=loops['components_final'], mapped=built['pose_source'],
                mapped_frames=built['frames_posed'], map_points=built['points'],
                map_dir=str((output / 'global_map').resolve()))


def make_kitti_map(args, output):
    dataset = KittiDataset(args.data_root)
    sequence = dataset.sequence(args.sequence)
    output.mkdir(parents=True, exist_ok=True)
    loop_summary = None
    if args.poses == 'python':
        vo_poses = ROOT / f'results/kitti{args.sequence}_vo_ba/estimated_poses.txt'
        if vo_poses.exists():
            print(f'Reusing this project\'s VO poses: {vo_poses}', flush=True)
        else:
            run('run_kitti_vo_ba.py', '--data-root', args.data_root, '--sequence', args.sequence,
                '--results-dir', output / 'vo')
            vo_poses = output / 'vo' / 'estimated_poses.txt'
        run('run_kitti_loop_closure.py', '--data-root', args.data_root, '--sequence', args.sequence,
            '--vo-poses', vo_poses, '--output', output / 'loop_closure')
        poses = output / 'loop_closure' / 'optimized_poses.txt'
        label = "this project's VO + windowed BA + own loop closure"
        loop_summary = json.loads((output / 'loop_closure' / 'summary.json').read_text())
    elif args.poses == 'ground-truth':
        if sequence.poses_file is None:
            raise SystemExit(f'No ground-truth poses for KITTI {args.sequence}')
        poses, label = sequence.poses_file, 'KITTI ground truth'
    elif args.poses == 'orbslam3':
        label = 'ORB-SLAM3 stereo (external C++, comparison baseline), loop closure on'
        poses = ROOT / f'results/orbslam3_kitti{args.sequence}/CameraTrajectory.txt'
        if not poses.exists():
            binary = ORBSLAM3_DIR / 'Examples/Stereo/stereo_kitti'
            for needed in (binary, ORBSLAM3_DIR / 'Vocabulary/ORBvoc.txt'):
                if not needed.exists():
                    raise SystemExit(f'ORB-SLAM3 is missing ({needed}); pass --poses ground-truth or a pose file.')
            print(f'\n=== ORB-SLAM3 stereo_kitti on {args.sequence} ===', flush=True)
            with (output / 'orbslam3.log').open('w') as log:
                result = subprocess.run([binary, ORBSLAM3_DIR / 'Vocabulary/ORBvoc.txt',
                                         kitti_settings(args.sequence), sequence.sequence_dir],
                                        cwd=output, stdout=log, stderr=subprocess.STDOUT)
            poses = output / 'CameraTrajectory.txt'
            if not poses.exists():
                raise SystemExit(f'ORB-SLAM3 wrote no trajectory (exit {result.returncode}); see {output / "orbslam3.log"}')
    else:
        poses, label = Path(args.poses), f'pose file {Path(args.poses).name}'
    map_dir = output / 'global_map'
    run('build_kitti_map.py', '--data-root', args.data_root, '--sequence', args.sequence, '--poses', poses,
        '--pose-label', label, '--output', map_dir)
    built = json.loads((map_dir / 'summary.json').read_text())
    result = dict(kind=f'KITTI {args.sequence}', poses=str(Path(poses).resolve()), pose_system=label,
                  frames=built['frames'], mapped_frames=built['frames_fused'], map_points=built['points'],
                  map_dir=str(map_dir.resolve()))
    if loop_summary is not None:
        result.update(loops=loop_summary['loops'],
                      rmse_m_vo_only=(loop_summary['vo_only'] or {}).get('position_rmse_m'),
                      rmse_m_with_loop_closure=(loop_summary['with_loop_closure'] or {}).get('position_rmse_m'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True, help='Recording folder, or a KITTI dataset folder')
    parser.add_argument('--calibration-dir', help='Default: the calibration in results/ made for this recording')
    parser.add_argument('--confirm-camera-setup', action='store_true',
                        help='The calibration was made for another recording of the same, unchanged rig')
    parser.add_argument('--tracker', choices=['ba', 'klt', 'orbslam3'], default='ba',
                        help="Own recordings: this project's VO (default) or ORB-SLAM3 as a comparison baseline")
    parser.add_argument('--sequence', help='KITTI sequence (e.g. 00); makes this a KITTI run')
    parser.add_argument('--poses', default='python',
                        help="KITTI only: python (this project's VO + loop closure, default), orbslam3 "
                             '(comparison baseline), ground-truth, or a KITTI-format pose file')
    parser.add_argument('--output', help='Default: results/<folder>_map_<pipeline>')
    parser.add_argument('--skip-check', action='store_true', help='Skip the capture check')
    parser.add_argument('--no-view', action='store_true', help='Do not open the viewer window')
    args = parser.parse_args()
    root = Path(args.data_root).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f'No folder {root}')
    kitti = args.sequence is not None or not (root / 'timestamps.csv').exists()
    if kitti and args.sequence is None:
        found = KittiDataset(root).find_sequences()
        if not found:
            raise SystemExit(f'{root} has no timestamps.csv and no KITTI sequences.')
        args.sequence = found[0]
        print(f'KITTI folder; using sequence {args.sequence} (choose with --sequence)', flush=True)
    output = (Path(args.output) if args.output else
              default_output(root, args.sequence if kitti else None, pipeline_name(kitti, args.tracker, args.poses)))
    summary = make_kitti_map(args, output) if kitti else make_own_recording_map(args, output)
    summary['note'] = ('KITTI has ground truth; compare poses separately.' if kitti else
                       'No ground truth: lengths are in calibrated units and unvalidated.')
    (output / 'make_map_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\n=== Result ===')
    for key, value in summary.items():
        print(f'{key}: {value}')
    if not args.no_view:
        run('view_global_map.py', '--map-dir', summary['map_dir'])


if __name__ == '__main__':
    main()
