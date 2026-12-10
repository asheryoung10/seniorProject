"""Join a second pose component of the SAME recording to the main one with verified stereo loops.

run_loop_closure.py shortlists loop candidates by thumbnail similarity (top 8, >= 0.5). Revisits seen
from a different angle can miss that shortlist. Here every keyframe pair across the two components is
ranked by the number of ORB matches instead, and the best pairs are checked with the same two-way
stereo PnP test (loop_closure.verify_loop). Each verified pair gives one estimate of the rigid
transform from the second component into the main one; the estimates must agree before anything is joined.

    python3 experiments/room_v2/join_components.py --data-root REC --calibration-dir CAL --vo-dir VO --main 0 --other 1
Writes VO/joined/optimized_poses.csv (same columns as loop_closure/optimized_poses.csv) and joined/report.json."""
import argparse, csv, json
import cv2, numpy as np
from common import *
from build_global_map import load_component
from features import match_orb
import loop_closure
from loop_closure import verify_loop
from odometry import estimate_motion

MIN_INLIER_RATIO = .4


def pnp_between(source, target, intrinsic, min_inliers):
    """loop_closure.pnp_between with a configurable inlier-ratio floor (that module fixes it at 0.4)."""
    paired = [m for m in match_orb(source['features'][1], target['features'][1], 3000)
              if m.distance <= 50 and m.queryIdx in source['points']]
    if len(paired) < min_inliers:
        return None, len(paired)
    try:
        transform, mask, _ = estimate_motion([source['points'][m.queryIdx] for m in paired],
                                             [target['features'][0][m.trainIdx].pt for m in paired], intrinsic)
    except (RuntimeError, ValueError):
        return None, 0
    if mask.sum() < min_inliers or mask.mean() < MIN_INLIER_RATIO:
        return None, int(mask.sum())
    return transform, int(mask.sum())


def keyframe(session, index):
    left, right = session.read_pair(index)
    features, right_features = session.detect(left), session.detect(right)
    return dict(features=features, points=session.stereo_points(index, features, right_features))


def rotation_angle(r):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(r)[0])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', required=True); p.add_argument('--calibration-dir', required=True)
    p.add_argument('--vo-dir', required=True, type=Path); p.add_argument('--main', type=int, default=0); p.add_argument('--other', type=int, default=1)
    p.add_argument('--step', type=int, default=6); p.add_argument('--pairs', type=int, default=120); p.add_argument('--min-inliers', type=int, default=30)
    p.add_argument('--min-inlier-ratio', type=float, default=.4, help='PnP inlier share; the two-way check and the consensus below still apply')
    p.add_argument('--input', type=Path, help='poses CSV to start from (default VO/loop_closure/optimized_poses.csv); lets joins be chained')
    p.add_argument('--output-name', default='joined', help='sub-folder of VO for optimized_poses.csv and report.json')
    p.add_argument('--agree-m', type=float, default=.10, help='link transforms within this translation of the central one agree')
    p.add_argument('--agree-deg', type=float, default=3., help='... and within this rotation')
    p.add_argument('--partial-within', type=int, default=0,
                   help='if links come from one moment, still join the frames within this many frames of them (0 = refuse)')
    p.add_argument('--min-link-spread', type=int, default=0,
                   help='agreeing links must include two whose frames in the other piece are at least this many frames apart '
                        '(links from one moment are one view, not independent evidence)')
    a = p.parse_args()
    global MIN_INLIER_RATIO
    MIN_INLIER_RATIO = a.min_inlier_ratio
    loop_closure.pnp_between = pnp_between  # verify_loop looks the function up at call time
    csv_path = a.input or a.vo_dir / 'loop_closure/optimized_poses.csv'
    _, ids0, poses0 = load_component(csv_path, a.main); _, ids1, poses1 = load_component(csv_path, a.other)
    s = open_session(a.data_root, a.calibration_dir); idx = frame_index(s)
    k0 = {int(f): keyframe(s, idx[int(f)]) for f in ids0[::a.step]}; k1 = {int(f): keyframe(s, idx[int(f)]) for f in ids1[::a.step]}
    k0 = {f: k for f, k in k0.items() if len(k['points']) >= 20}; k1 = {f: k for f, k in k1.items() if len(k['points']) >= 20}
    print(f'{len(k0)} x {len(k1)} keyframes', flush=True)
    scores = []
    for f1, b in k1.items():
        for f0, c in k0.items():
            good = [m for m in match_orb(c['features'][1], b['features'][1], 3000) if m.distance <= 50 and m.queryIdx in c['points']]
            scores.append((len(good), f0, f1))
    scores.sort(reverse=True)
    pose0 = dict(zip(ids0.tolist(), poses0)); pose1 = dict(zip(ids1.tolist(), poses1))
    estimates, verified = [], []
    for n, f0, f1 in scores[:a.pairs]:
        z, info = verify_loop(k0[f0], k1[f1], s.intrinsic, min_inliers=a.min_inliers)
        if z is None: continue
        t = pose0[f0] @ z @ np.linalg.inv(pose1[f1])  # maps component `other` into component `main`
        estimates.append(t); verified.append(dict(main_frame=f0, other_frame=f1, orb_matches=n, **info, z=z[:3].round(6).tolist()))
    print(f'{len(estimates)} verified of {min(a.pairs, len(scores))} candidates', flush=True)
    report = dict(main=a.main, other=a.other, min_inliers=a.min_inliers, min_inlier_ratio=a.min_inlier_ratio, agree_m=a.agree_m, agree_deg=a.agree_deg, candidates=min(a.pairs, len(scores)), verified=verified)
    if len(estimates) < 3:
        report['joined'] = False; report['reason'] = 'fewer than 3 verified cross-component loops'
    else:
        T = np.array(estimates); centre = np.median(T[:, :3, 3], axis=0)
        # consensus: estimates whose translation and rotation agree with the median
        best = min(range(len(T)), key=lambda i: np.linalg.norm(T[i, :3, 3] - centre) + .02 * sum(rotation_angle(T[i, :3, :3].T @ T[j, :3, :3]) for j in range(len(T))) / len(T))
        agree = [i for i in range(len(T)) if np.linalg.norm(T[i, :3, 3] - T[best, :3, 3]) < a.agree_m and rotation_angle(T[i, :3, :3].T @ T[best, :3, :3]) < a.agree_deg]
        spread_t = [float(np.linalg.norm(T[i, :3, 3] - T[best, :3, 3])) for i in agree]
        spread_r = [rotation_angle(T[i, :3, :3].T @ T[best, :3, :3]) for i in agree]
        report.update(agreeing=len(agree), agreeing_pairs=[verified[i] for i in agree], translation_spread_m=float(np.median(spread_t)), rotation_spread_deg=float(np.median(spread_r)))
        spread = int(np.ptp([verified[i]['other_frame'] for i in agree])) if agree else 0
        report['agreeing_other_frame_spread'] = spread
        if len(agree) < 3 or len(agree) < .5 * len(T):
            report['joined'] = False; report['reason'] = 'verified loops disagree on the transform'
        elif spread < a.min_link_spread and not a.partial_within:
            report['joined'] = False; report['reason'] = f'agreeing loops all come from one moment ({spread} frames apart < {a.min_link_spread})'
        else:
            # links from one moment anchor only nearby frames: farther frames of that piece may have drifted
            near = None
            if spread < a.min_link_spread:
                links_at = np.array([verified[i]['other_frame'] for i in agree])
                near = lambda f: np.min(np.abs(links_at - f)) <= a.partial_within
                report['partial'] = f'only frames within {a.partial_within} of the link frames ({links_at.min()}-{links_at.max()}) joined'
            # average the agreeing transforms (rotation via SVD of the summed matrices)
            u, _, vt = np.linalg.svd(T[agree, :3, :3].sum(0)); R = u @ vt
            if np.linalg.det(R) < 0: u[:, -1] *= -1; R = u @ vt
            joint = np.eye(4); joint[:3, :3] = R; joint[:3, 3] = T[agree, :3, 3].mean(0)
            report.update(joined=True, transform_other_to_main=joint.tolist())
            # residual of each agreeing loop after applying the averaged transform
            report['loop_residuals_after'] = [dict(t_m=float(np.linalg.norm(T[i, :3, 3] - joint[:3, 3])), r_deg=rotation_angle(T[i, :3, :3].T @ R)) for i in agree]
            out = a.vo_dir / a.output_name; out.mkdir(exist_ok=True)
            rows = list(csv.DictReader(open(csv_path))); names = ['r00', 'r01', 'r02', 't0', 'r10', 'r11', 'r12', 't1', 'r20', 'r21', 'r22', 't2']
            for r in rows:
                if int(r['component']) == a.other and (near is None or near(int(r['source_frame_id']))):
                    m = np.eye(4); m[:3] = np.array([float(r[k]) for k in names]).reshape(3, 4); m = joint @ m
                    r.update({k: f'{v:.6f}' for k, v in zip(names, m[:3].ravel())}); r['component'] = str(a.main)
            with open(out / 'optimized_poses.csv', 'w', newline='') as stream:
                w = csv.DictWriter(stream, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (a.vo_dir / a.output_name).mkdir(exist_ok=True)
    (a.vo_dir / a.output_name / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('verified', 'agreeing_pairs')}, indent=1))


if __name__ == '__main__':
    main()
