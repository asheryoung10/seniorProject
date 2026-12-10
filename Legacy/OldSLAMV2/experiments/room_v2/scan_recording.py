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
 6. room_objects.py: floor / walls / ceiling / separate objects with size-based names -> objects/
    wall_layers.py: wall surfaces from what the cameras saw (measured / seen-plain / opening) -> objects/walls.png
    dense_room.py: dense photo-coloured cloud for walking through (walk_room.py) -> dense/room_points.ply
    room_sketch.py: the room as a plain box (estimated) with the measured furniture inside -> objects/room_sketch.png
Since 18 Nov 2026: rows off by > 0.7 px get a fitted row correction (row_offset_fit.py); every map piece with
>= 40 frames is tried for a join (links must agree within 25 cm / 8 deg; links from one moment join only the frames
within 50 of them); IMU levelling is used when planes and IMU agree within 2.5 deg (was 1.5).
Every step's command and result are written to report.json.
"""
import argparse, csv, json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; PROJECT = HERE.parents[1]
SRC = next((d for d in [PROJECT / 'src', *sorted(PROJECT.glob('*src'))] if (d / 'export_session.py').is_file()), PROJECT / 'src')  # 'src' or a renamed copy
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
    p.add_argument('--no-row-fit', action='store_true', help='Do not fit a row correction when rows are off by more than 0.7 px')
    p.add_argument('--min-join-frames', type=int, default=40, help='try to join every other map piece with at least this many frames')
    p.add_argument('--join-agree', type=float, nargs=2, default=[.25, 8.], metavar=('M', 'DEG'),
                   help='verified links agree when within M metres and DEG degrees (default .25 8; join_components default is .10 3)')
    p.add_argument('--imu-axis-max-deg', type=float, default=2.5,
                   help='use the IMU only if floor/ceiling planes and IMU gravity agree within this median angle (was 1.5)')
    p.add_argument('--reuse-vo', action='store_true', help='keep an existing vo/ (VO + loop closure) in the output folder and start at the joins')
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
    if rows['median_abs_dv_px'] > .7 and not a.no_row_fit:
        # small rig shift since calibration: fit a row correction on this recording, then check again
        r = subprocess.run([PY, E / 'row_offset_fit.py', str(data), str(cal), '--write', '--json'], cwd=E, capture_output=True, text=True)
        fit = json.loads([l for l in r.stdout.splitlines() if l.startswith('{')][-1]); report['row_fit'] = fit
        r = subprocess.run([PY, E / 'row_check.py', str(data), str(cal), '--json'], cwd=E, capture_output=True, text=True)
        rows = json.loads([l for l in r.stdout.splitlines() if l.startswith('{')][-1]); report['row_check_after_fit'] = rows; save()
        report['notes'].append(f"row correction applied: rows were off by {fit['before']['median_dv_px']:+.2f} px (rig nudged since calibration?); "
                               f"median |dv| now {rows['median_abs_dv_px']:.2f} px. Depth scale was not re-checked for this recording.")
        print(f"[row fit] correction {fit['fit']} -> median |dv| {rows['median_abs_dv_px']:.2f} px, within 1.5 px {rows['within_1p5']:.0%}", flush=True)
    if (rows['median_abs_dv_px'] > 1.2 or rows['within_1p5'] < .6) and not a.skip_row_check:
        report['result'] = 'stopped: left/right rows do not line up with this calibration (camera mount moved?). Recalibrate.'; save()
        raise SystemExit(report['result'])

    # 2. VO + loop closure
    vo = out / 'vo'
    if a.reuse_vo and (vo / 'loop_closure/summary.json').is_file():
        report['notes'].append('VO and loop closure reused from an earlier run in this folder')
    else:
        run([PY, W, SRC / 'run_stereo_export_vo.py', '--data-root', data, '--calibration-dir', cal, '--recovery', '--front-end', 'klt',
             '--max-depth', 6, '--output', vo], log, report, 'visual odometry')
        run([PY, W, SRC / 'run_loop_closure.py', '--data-root', data, '--calibration-dir', cal, '--vo-dir', vo,
             '--keyframe-step', 2, '--min-separation-s', 8], log, report, 'loop closure')
    comps = sorted(json.loads((vo / 'loop_closure/summary.json').read_text())['components'], key=lambda c: -c['posed_frames'])
    total = sum(1 for _ in open(data / 'timestamps.csv'))
    main_c = comps[0]['component']; report['components'] = [(c['component'], c['posed_frames']) for c in comps[:4]]
    print(f"[poses] largest map {comps[0]['posed_frames']} of {total} frames", flush=True)
    poses_csv = vo / 'loop_closure/optimized_poses.csv'; join_reports = []

    # 3. join the other large components, largest first; each join needs >= 3 verified links that agree
    joined_n, current = 0, None
    for c in comps[1:]:
        if c['posed_frames'] < a.min_join_frames:
            break
        name_j = f"joined_{c['component']}"
        run([PY, E / 'join_components.py', '--data-root', data, '--calibration-dir', cal, '--vo-dir', vo, '--main', main_c,
             '--other', c['component'], '--step', 4, '--pairs', 250, '--min-inlier-ratio', .25, '--output-name', name_j,
             '--agree-m', a.join_agree[0], '--agree-deg', a.join_agree[1], '--min-link-spread', 40, '--partial-within', 50]
            + (['--input', current] if current else []), log, report, f"join component {c['component']}", check=False)
        jr = vo / name_j / 'report.json'
        if jr.is_file() and json.loads(jr.read_text()).get('joined'):
            rj = json.loads(jr.read_text()); current = vo / name_j / 'optimized_poses.csv'; join_reports.append(jr)
            n_j = sum(1 for r in csv.DictReader(open(current)) if int(r['component']) == main_c) - comps[0]['posed_frames'] - joined_n; joined_n += n_j
            report['notes'].append(f"map piece {c['component']} ({c['posed_frames']} frames): {n_j} frames joined" + (f" ({rj['partial']})" if rj.get('partial') else ''))
        else:
            reason = json.loads(jr.read_text()).get('reason', 'join failed') if jr.is_file() else 'join failed'
            report['notes'].append(f"map piece {c['component']} ({c['posed_frames']} frames) not joined: {reason}")
    if current:
        poses_csv = current
    print(f"[poses] after joining: {comps[0]['posed_frames'] + joined_n} of {total} frames in one map", flush=True)
    save()
    vo_used = out / 'vo_used'; (vo_used / 'loop_closure').mkdir(parents=True, exist_ok=True); shutil.copy(poses_csv, vo_used / 'loop_closure/optimized_poses.csv')
    component = main_c

    # 4. IMU levelling (tilt only) and common floor/ceiling heights
    if (rec / 'quaternion.csv').is_file():
        common = [PY, E / 'level_pose_graph.py', '--vo-dir', vo, '--initial', vo_used / 'loop_closure/optimized_poses.csv', '--recording', rec,
                  '--component', component] + (['--join-report', *join_reports] if join_reports else [])
        ok = run(common + ['--output', out / 'vo_level_a'], log, report, 'IMU tilt (axis from poses)', check=False)
        if ok:
            ok = run([PY, E / 'imu_extrinsic_from_planes.py', out / 'vo_level_a/loop_closure/optimized_poses.csv', rec, cal, '--step', 2,
                      '--output', out / 'imu_extrinsic.json'], log, report, 'IMU axis from floor/ceiling planes', check=False)
        if ok:
            ext = json.loads((out / 'imu_extrinsic.json').read_text())
            ext.setdefault('angle_plane_vs_imu_with_plane_fitted_X_deg', dict(median=99.))
            report['imu_axis'] = {k: ext[k] for k in ext if k != 'camera_to_imu_rotation'}
            if ext['frames_with_horizontal_plane'] < 15 or ext['angle_plane_vs_imu_with_plane_fitted_X_deg']['median'] > a.imu_axis_max_deg:  # noqa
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
    run([PY, W, SRC / 'colorize_room_mesh.py', '--surface-dir', fused, '--output', final, '--frame-step', 3], log, report, 'photo colouring')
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
    run([PY, E / 'dense_room.py', '--data-root', data, '--calibration-dir', cal, '--surface-dir', final, '--output', out / 'dense/room_points.ply'],
        log, report, 'dense walk-through cloud', check=False)
    run([PY, E / 'inside_views.py', final / 'inside_views.png', f'{name}={final}'], log, report, 'inside views', check=False)
    if (out / 'structure/planes.json').is_file() and 'floor_normal_up' in json.loads((out / 'structure/planes.json').read_text()):
        run([PY, E / 'dollhouse.py', out / 'structure', final / 'dollhouse.png', '--layers', 'structured', '--title', name], log, report, 'dollhouse view', check=False)
    if (final / 'measured_points.ply').is_file():
        if run([PY, E / 'room_objects.py', '--dir', final, '--output', out / 'objects'], log, report, 'objects (where is what)', check=False):
            run([PY, E / 'wall_layers.py', '--objects', out / 'objects'], log, report, 'wall surfaces (seen walls)', check=False)
            run([PY, E / 'room_sketch.py', '--objects', out / 'objects', '--final', final], log, report, 'room sketch (box + furniture)', check=False)
    summary = json.loads((fused / 'summary.json').read_text())
    report['result'] = dict(frames_fused=summary['frames_fused'], frames_total=total, mesh_triangles=summary['mesh_triangles'],
                            surface_area_m2=summary['surface_area_m2'], area_in_largest_piece=summary['area_in_largest_component'])
    save()
    print(json.dumps(dict(result=report['result'], notes=report['notes']), indent=1))
    print(f'\nOpen:  python3 experiments/room_v2/view_room_v2.py --dir "{final.relative_to(PROJECT)}"')
    if (out / 'objects/objects.json').is_file():
        print(f'Objects: python3 experiments/room_v2/view_objects.py --dir "{(out / "objects").relative_to(PROJECT)}"   '
              f'(also objects/floor_plan.png, object_photos.png)')
        print(f'Walk through: python3 experiments/room_v2/walk_room.py --dir "{out.relative_to(PROJECT)}"   (Fly mode, W/A/S/D)')
        print(f'Room sketch: open "{(out / "objects/room_sketch.png").relative_to(PROJECT)}"   or   '
              f'python3 experiments/room_v2/room_sketch.py --objects "{(out / "objects").relative_to(PROJECT)}" --show')


if __name__ == '__main__':
    main()
