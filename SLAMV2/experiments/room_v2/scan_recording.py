"""Whole room_v2 pipeline for one recording folder, with checks that stop or fall back instead of
producing a misleading model.

    python3 experiments/room_v2/scan_recording.py "<recording folder>" [--name NAME] [--voxel .04]

<recording folder> contains stereo_export/ (left/, right/, timestamps.csv) and optionally quaternion.csv.
Output: results/scans/<name>/ ; the model is final/, open it with
    python3 experiments/room_v2/view_room_v2.py --dir results/scans/<name>/final

Steps and checks
 0. Calibration: results/ninja_room_scan_v2/calibration_field (bias field from the 9 Nov Ninja Box session)
    copied with this recording's path. It only holds if the cameras were not touched since then.
 1. Row check on ~30 frames: median |dv| must be <= 1.2 px and >= 60 % of matches within 1.5 px,
    otherwise STOP (stereo depth would be wrong; recalibrate first).
 2. KLT VO with recovery + offline loop closure (src/ scripts, unchanged).
 3. If a second component has >= 50 frames: join_components.py; joined only if >= 3 verified links agree.
 4. If quaternion.csv exists: camera-IMU axis from floor/ceiling planes, IMU tilt priors, then common
    floor/ceiling heights. Each step is skipped (with a note) when it lacks data.
 5. Fusion (matcher E, agreement with 1 other frame), photo colouring, plane layers, figures.
Every step's command and result are written to report.json.
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; PROJECT = HERE.parents[1]
CAL_SOURCE = PROJECT / 'results/ninja_room_scan_v2/calibration_field'
PY = sys.executable


def run(cmd, log, report, step, check=True):
    print(f'[{step}] ' + ' '.join(str(c) for c in cmd[1:4]) + ' ...', flush=True)
    with open(log, 'a') as stream:
        stream.write(f'\n### {step}\n' + ' '.join(map(str, cmd)) + '\n'); stream.flush()
        result = subprocess.run([str(c) for c in cmd], cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT)
    report['steps'].append(dict(step=step, command=[str(c) for c in cmd], returncode=result.returncode))
    if check and result.returncode:
        raise SystemExit(f'step {step} failed; see {log}')
    return result.returncode == 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('recording', type=Path); p.add_argument('--name'); p.add_argument('--voxel', type=float, default=.04)
    p.add_argument('--skip-row-check', action='store_true', help='Run even if rectification looks wrong (results will be unreliable)')
    a = p.parse_args()
    rec = a.recording.expanduser().resolve(); data = rec / 'stereo_export'
    if not (data / 'timestamps.csv').is_file():
        raise SystemExit(f'{data}/timestamps.csv not found')
    name = a.name or ''.join(c if c.isalnum() else '_' for c in rec.name).strip('_')[:60]
    out = PROJECT / 'results/scans' / name; out.mkdir(parents=True, exist_ok=True); log = out / 'pipeline.log'
    report = dict(recording=str(rec), output=str(out), steps=[], notes=[])
    save = lambda: (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    E = HERE; W = E / 'with_offset.py'

    cal = out / 'calibration'; cal.mkdir(exist_ok=True)
    model = json.loads((CAL_SOURCE / 'stereo_calibration.json').read_text()); model['recording_root'] = str(data)
    (cal / 'stereo_calibration.json').write_text(json.dumps(model, indent=2) + '\n'); shutil.copy(CAL_SOURCE / 'right_shift_field.npy', cal)

    # 1. rectification check
    r = subprocess.run([PY, E / 'row_check.py', str(data), str(cal), '--json'], cwd=E, capture_output=True, text=True)
    rows = json.loads([l for l in r.stdout.splitlines() if l.startswith('{')][-1]); report['row_check'] = rows; save()
    print(f"[row check] median |dv| {rows['median_abs_dv_px']:.2f} px, within 1.5 px {rows['within_1p5']:.0%}", flush=True)
    if (rows['median_abs_dv_px'] > 1.2 or rows['within_1p5'] < .6) and not a.skip_row_check:
        report['result'] = 'stopped: left/right rows do not line up with this calibration (camera mount moved?). Recalibrate.'; save()
        raise SystemExit(report['result'])

    # 2. VO + loop closure
    vo = out / 'vo'
    run([PY, W, PROJECT / 'src/run_stereo_export_vo.py', '--data-root', data, '--calibration-dir', cal, '--recovery', '--front-end', 'klt',
         '--max-depth', 6, '--output', vo], log, report, 'visual odometry')
    run([PY, W, PROJECT / 'src/run_loop_closure.py', '--data-root', data, '--calibration-dir', cal, '--vo-dir', vo,
         '--keyframe-step', 2, '--min-separation-s', 8], log, report, 'loop closure')
    comps = sorted(json.loads((vo / 'loop_closure/summary.json').read_text())['components'], key=lambda c: -c['posed_frames'])
    total = sum(1 for _ in open(data / 'timestamps.csv'))
    main_c = comps[0]['component']; report['components'] = [(c['component'], c['posed_frames']) for c in comps[:4]]
    print(f"[poses] largest map {comps[0]['posed_frames']} of {total} frames", flush=True)
    poses_csv = vo / 'loop_closure/optimized_poses.csv'; join_report = None

    # 3. join the second component
    if len(comps) > 1 and comps[1]['posed_frames'] >= 50:
        run([PY, E / 'join_components.py', '--data-root', data, '--calibration-dir', cal, '--vo-dir', vo, '--main', main_c,
             '--other', comps[1]['component'], '--step', 4, '--pairs', 250, '--min-inlier-ratio', .25], log, report, 'join components', check=False)
        jr = vo / 'joined/report.json'
        if jr.is_file() and json.loads(jr.read_text()).get('joined'):
            poses_csv = vo / 'joined/optimized_poses.csv'; join_report = jr
            report['notes'].append(f"second map ({comps[1]['posed_frames']} frames) joined")
        else:
            report['notes'].append(f"second map ({comps[1]['posed_frames']} frames) could not be joined; only the largest map is used")
    save()
    vo_used = out / 'vo_used'; (vo_used / 'loop_closure').mkdir(parents=True, exist_ok=True); shutil.copy(poses_csv, vo_used / 'loop_closure/optimized_poses.csv')
    component = main_c

    # 4. IMU levelling (tilt only) and common floor/ceiling heights
    if (rec / 'quaternion.csv').is_file():
        common = [PY, E / 'level_pose_graph.py', '--vo-dir', vo, '--initial', vo_used / 'loop_closure/optimized_poses.csv', '--recording', rec,
                  '--component', component] + (['--join-report', join_report] if join_report else [])
        ok = run(common + ['--output', out / 'vo_level_a'], log, report, 'IMU tilt (axis from poses)', check=False)
        if ok:
            ok = run([PY, E / 'imu_extrinsic_from_planes.py', out / 'vo_level_a/loop_closure/optimized_poses.csv', rec, cal, '--step', 2,
                      '--output', out / 'imu_extrinsic.json'], log, report, 'IMU axis from floor/ceiling planes', check=False)
        if ok:
            ext = json.loads((out / 'imu_extrinsic.json').read_text())
            ext.setdefault('angle_plane_vs_imu_with_plane_fitted_X_deg', dict(median=99.))
            report['imu_axis'] = {k: ext[k] for k in ext if k != 'camera_to_imu_rotation'}
            if ext['frames_with_horizontal_plane'] < 15 or ext['angle_plane_vs_imu_with_plane_fitted_X_deg']['median'] > 1.5:  # noqa
                ok = False; report['notes'].append('IMU axis not trusted (too few floor/ceiling views or large residual); no IMU levelling')
        elif 'IMU axis' not in ' '.join(report['notes']):
            report['notes'].append('IMU levelling skipped (a step failed; see pipeline.log)')
        if ok:
            ok = run(common + ['--extrinsic', out / 'imu_extrinsic.json', '--output', out / 'vo_level_b'], log, report, 'IMU tilt (plane axis)', check=False)
        if ok:
            run([PY, E / 'horizontal_offsets.py', out / 'vo_level_b', cal, out / 'horizontal_offsets.json', '--data-root', data], log, report, 'floor/ceiling offsets', check=False)
            hp = json.loads((out / 'horizontal_offsets.json').read_text())['planes'] if (out / 'horizontal_offsets.json').is_file() else []
            if sum(1 for h in hp if h['kind'] == 'ceiling') + sum(1 for h in hp if h['offset_m'] < -1.1) >= 10:
                if run(common + ['--extrinsic', out / 'imu_extrinsic.json', '--height-planes', out / 'horizontal_offsets.json', '--output', out / 'vo_level_c'],
                       log, report, 'common floor/ceiling height', check=False):
                    vo_used, component = out / 'vo_level_c', 0
                    report['notes'].append('IMU tilt + common floor/ceiling height applied')
            else:
                vo_used, component = out / 'vo_level_b', 0
                report['notes'].append('IMU tilt applied; too few floor/ceiling views for the height step')
    else:
        report['notes'].append('no quaternion.csv: map is not levelled')
    save()

    # 5. fusion, colour, planes, figures
    fused = out / 'fusion'
    run([PY, E / 'fuse_room.py', '--data-root', data, '--calibration-dir', cal, '--poses-dir', vo_used, '--component', component, '--matcher', 'E',
         '--max-depth', 5, '--num-disparities', 112, '--min-weight', 3, '--agree', 1, '--agree-tolerance', .08, '--frame-step', 1,
         '--voxel', a.voxel, '--min-component-area', .05, '--output', fused], log, report, 'TSDF fusion')
    final = out / 'final'
    run([PY, W, PROJECT / 'src/colorize_room_mesh.py', '--surface-dir', fused, '--output', final, '--frame-step', 3], log, report, 'photo colouring')
    run([PY, E / 'fit_room_planes.py', '--surface-dir', final, '--output', out / 'structure', '--min-area', 1.0, '--cutaway-height', 1.7], log, report, 'plane layers', check=False)
    shutil.copy(final / 'mesh.ply', final / 'measured_mesh.ply')
    for f in ('planes_supported.ply', 'planes_gap_filled.ply', 'planes.json', 'measured_cutaway.ply'):
        if (out / 'structure' / f).is_file(): shutil.copy(out / 'structure' / f, final / f)
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(str(final / 'mesh.ply')); sm = m.filter_smooth_taubin(number_of_iterations=12); sm.vertex_colors = m.vertex_colors
    sm.compute_vertex_normals(); o3d.io.write_triangle_mesh(str(final / 'measured_mesh_smooth.ply'), sm)
    for f in ('planes_supported.ply', 'planes_gap_filled.ply'):
        if not (final / f).is_file(): o3d.io.write_triangle_mesh(str(final / f), o3d.geometry.TriangleMesh())
    run([PY, E / 'dense_points.py', '--data-root', data, '--calibration-dir', cal, '--surface-dir', final, '--output', final / 'measured_points.ply'],
        log, report, 'multi-frame point cloud', check=False)
    run([PY, E / 'inside_views.py', final / 'inside_views.png', f'{name}={final}'], log, report, 'inside views', check=False)
    if (out / 'structure/planes.json').is_file() and 'floor_normal_up' in json.loads((out / 'structure/planes.json').read_text()):
        run([PY, E / 'dollhouse.py', out / 'structure', final / 'dollhouse.png', '--layers', 'structured', '--title', name], log, report, 'dollhouse view', check=False)
    summary = json.loads((fused / 'summary.json').read_text())
    report['result'] = dict(frames_fused=summary['frames_fused'], frames_total=total, mesh_triangles=summary['mesh_triangles'],
                            surface_area_m2=summary['surface_area_m2'], area_in_largest_piece=summary['area_in_largest_component'])
    save()
    print(json.dumps(dict(result=report['result'], notes=report['notes']), indent=1))
    print(f'\nOpen:  python3 experiments/room_v2/view_room_v2.py --dir "{final.relative_to(PROJECT)}"')


if __name__ == '__main__':
    main()
