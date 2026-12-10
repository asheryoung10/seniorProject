"""Re-optimise a pose graph with gravity (tilt) priors from the IMU orientation log.

Same graph as src/run_loop_closure.py: VO odometry edges between keyframes of each segment (sigma .005 rad,
.02 m per sqrt(frame gap)), the verified loop edges from loops.json, and optionally the cross-component
links from join_components.py. Added: one unary factor per keyframe that asks the camera's vertical
(IMU gravity rotated by the fitted camera-to-IMU rotation) to match the map's vertical. Only tilt is
constrained; heading and position come from vision alone. The IMU is not used for tracking.

    python3 experiments/room_v2/level_pose_graph.py --vo-dir VO --recording REC_DIR --initial CSV --output OUT_VO_DIR
"""
import argparse, csv, json
import numpy as np
from common import *
from pose_graph import PoseGraph, exp_se3, edge_error, relative
from run_loop_closure import load_segments
from imu_tilt_check import load_imu, quat_to_matrix, fit, gravity_pairs
from build_global_map import load_component


class LevelGraph(PoseGraph):
    """PoseGraph plus unary tilt factors r = (R_i g_i) x up / sigma."""

    def __init__(self):
        super().__init__(); self.tilt = {}; self.height = {}; self.height_level = {}

    def add_height(self, key, offset, up, sigma_m, surface='ceiling'):
        """A horizontal surface seen `offset` metres above this camera along `up`: t . up + offset should equal
        one common level per surface (ceiling, floor)."""
        self.height[(key, surface)] = (float(offset), np.asarray(up, float), 1 / sigma_m)
        self.height_level.setdefault(surface, 0.)

    def height_residual(self, item, pose):
        off, up, w = self.height[item]
        return np.array([w * (pose[:3, 3] @ up + off - self.height_level[item[1]])])

    def add_tilt(self, key, gravity_cam, up, sigma_rad):
        self.tilt[key] = (np.asarray(gravity_cam, float), np.asarray(up, float), 1 / sigma_rad)

    def tilt_residual(self, key, pose):
        g, up, w = self.tilt[key]
        return w * np.cross(pose[:3, :3] @ g, up)

    def cost(self, poses=None, huber=1.0):
        poses = self.poses if poses is None else poses
        total = super().cost(poses, huber)
        for key in self.tilt:
            n = np.linalg.norm(self.tilt_residual(key, poses[key]))
            total += n ** 2 if n <= huber else 2 * huber * n - huber ** 2  # robust: IMU tilt can be off during fast motion
        for item in self.height:
            n = abs(self.height_residual(item, poses[item[0]])[0])
            total += n ** 2 if n <= huber else 2 * huber * n - huber ** 2
        return total

    def optimize(self, iterations=40, huber=1.0):
        fixed = {members[0] for members in self.components()}
        free = [key for key in sorted(self.poses) if key not in fixed]
        column = {key: 6 * n for n, key in enumerate(free)}
        damping, history = 1e-3, [self.cost(huber=huber)]
        for it in range(iterations):
            size = 6 * len(free); H = np.zeros((size, size)); grad = np.zeros(size)
            def add(blocks, r, weight):
                for a, ja in blocks.items():
                    ca = column[a]; grad[ca:ca + 6] += weight * ja.T @ r
                    for b, jb in blocks.items():
                        cb = column[b]; H[ca:ca + 6, cb:cb + 6] += weight * ja.T @ jb
            for e in self.edges:
                i, j = e['i'], e['j']; r = e['scale'] * edge_error(self.poses[i], self.poses[j], e['z'])
                n = np.linalg.norm(r); weight = 1. if not e['robust'] or n <= huber else huber / n
                blocks = {}
                for key in (i, j):
                    if key in fixed: continue
                    J = np.empty((6, 6))
                    for k in range(6):
                        step = np.zeros(6); step[k] = 1e-6; pert = self.poses[key] @ exp_se3(step)
                        ti, tj = (pert, self.poses[j]) if key == i else (self.poses[i], pert)
                        J[:, k] = (e['scale'] * edge_error(ti, tj, e['z']) - r) / 1e-6
                    blocks[key] = J
                add(blocks, r, weight)
            for key in self.tilt:
                if key in fixed: continue
                r = self.tilt_residual(key, self.poses[key]); n = np.linalg.norm(r); weight = 1. if n <= huber else huber / n
                J = np.zeros((3, 6))
                for k in range(3):
                    step = np.zeros(6); step[k] = 1e-6
                    J[:, k] = (self.tilt_residual(key, self.poses[key] @ exp_se3(step)) - r) / 1e-6
                add({key: J}, r, weight)
            for item in self.height:
                key = item[0]
                if key in fixed: continue
                r = self.height_residual(item, self.poses[key]); n = abs(r[0]); weight = 1. if n <= huber else huber / n
                J = np.zeros((1, 6))
                for k in range(6):
                    step = np.zeros(6); step[k] = 1e-6
                    J[:, k] = (self.height_residual(item, self.poses[key] @ exp_se3(step)) - r) / 1e-6
                add({key: J}, r, weight)
            while True:
                step = -np.linalg.solve(H + damping * np.diag(np.diag(H) + 1e-9), grad)
                trial = {k: (v @ exp_se3(step[column[k]:column[k] + 6]) if k in column else v) for k, v in self.poses.items()}
                c = self.cost(trial, huber)
                if c < history[-1]:
                    self.poses, damping = trial, max(damping / 3, 1e-9); history.append(c); break
                damping *= 4
                if damping > 1e8: return history
            print(f'iteration {it + 1}: cost {history[-1]:.1f}', flush=True)
            if history[-2] - history[-1] < 1e-6 * max(history[-2], 1): break
        return history


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--vo-dir', required=True, type=Path, help='VO run with segment_NNN/ and loop_closure/loops.json')
    p.add_argument('--initial', required=True, type=Path, help='optimized_poses.csv to start from (e.g. the joined one)')
    p.add_argument('--join-report', type=Path, nargs='*', default=[], help='join_components.py report.json file(s) whose agreeing pairs become edges')
    p.add_argument('--recording', required=True, type=Path); p.add_argument('--output', required=True, type=Path)
    p.add_argument('--component', type=int, default=0); p.add_argument('--keyframe-step', type=int, default=2)
    p.add_argument('--tilt-sigma-deg', type=float, default=1.5)
    p.add_argument('--height-planes', type=Path, help='horizontal_offsets.py JSON; ceilings (offset > 0.3 m) become common-height factors')
    p.add_argument('--height-sigma', type=float, default=.03)
    p.add_argument('--floor-below', type=float, default=1.1, help='lowest horizontal plane at least this far below the camera counts as floor')
    p.add_argument('--extrinsic', type=Path, help='JSON with camera_to_imu_rotation (e.g. from imu_extrinsic_from_planes.py); default: fit from the visual poses')
    a = p.parse_args()
    segments = load_segments(a.vo_dir)
    _, ids, poses = load_component(a.initial, a.component)
    start = dict(zip(ids.tolist(), poses))
    times = {}
    with open(a.recording / 'stereo_export/timestamps.csv') as stream:
        for row in csv.reader(stream): times[int(Path(row[1]).stem)] = int(row[0])
    imu_t, imu_q = load_imu(a.recording / 'quaternion.csv')
    pairs = gravity_pairs(ids, poses, times, imu_t, imu_q)
    X, up, angle_before = fit(pairs)
    if a.extrinsic:
        X = np.array(json.loads(a.extrinsic.read_text())['camera_to_imu_rotation'])
        R_ = np.array([q_[1] for q_ in pairs]); g_ = np.array([X @ q_[2] for q_ in pairs])
        up = np.einsum('nij,nj->i', R_, g_); up /= np.linalg.norm(up)
        angle_before = np.degrees(np.arccos(np.clip(np.sum(np.einsum('nji,j->ni', R_, up) * g_, 1), -1, 1)))
        print(f'using camera-to-IMU rotation from {a.extrinsic}', flush=True)
    print(f'before: tilt disagreement median {np.median(angle_before):.2f} deg, p90 {np.percentile(angle_before, 90):.2f}', flush=True)
    imu_gravity = {f: X @ z for f, _, z in pairs}
    g = LevelGraph(); seg_of, vo = {}, {}
    for number, seg in segments.items():
        chosen = [k for k in range(0, len(seg['ids']), a.keyframe_step) if seg['ids'][k] in start]
        prev = None
        for k in chosen:
            f = seg['ids'][k]; g.add_node(f, start[f]); seg_of[f] = number; vo[f] = seg['poses'][k]
            if prev is not None:
                gap = f - prev; g.add_edge(prev, f, relative(vo[prev], vo[f]), .005 * np.sqrt(gap), .02 * np.sqrt(gap), 'odometry')
            prev = f
            if f in imu_gravity: g.add_tilt(f, imu_gravity[f], up, np.radians(a.tilt_sigma_deg))
    loops = json.loads((a.vo_dir / 'loop_closure/loops.json').read_text()); used = 0
    nearest = lambda f: min(g.poses, key=lambda k: abs(k - f))
    for l in loops:
        fa, fb = l['frame_a'], l['frame_b']
        if fa in g.poses and fb in g.poses:
            g.add_edge(fa, fb, np.vstack([np.array(l['z']), [0, 0, 0, 1]]), .02, .05, 'loop', robust=True); used += 1
    for jr in a.join_report:
        rep = json.loads(jr.read_text())
        for pair in rep.get('agreeing_pairs', []):
            fa0, fb0 = pair['main_frame'], pair['other_frame']; fa, fb = nearest(fa0), nearest(fb0)
            if 'z' in pair and fa0 in start and fb0 in start:  # the link's own measurement, moved to the nearest keyframes
                z = np.vstack([np.array(pair['z']), [0, 0, 0, 1]])
                rel = relative(start[fa], start[fa0]) @ z @ relative(start[fb0], start[fb])
            else:
                rel = relative(start[fa], start[fb])
            g.add_edge(fa, fb, rel, .02, .05, 'join', robust=True)
    if a.height_planes:
        hp = json.loads(a.height_planes.read_text()); keys = np.array(sorted(g.poses))
        for r in hp['planes']:
            surface = 'ceiling' if r.get('kind') == 'ceiling' and r['offset_m'] > .3 else 'floor' if r['offset_m'] < -a.floor_below else None
            if surface is None or r['frame'] not in start: continue
            kf = int(keys[np.argmin(np.abs(keys - r['frame']))])
            if abs(kf - r['frame']) > 3: continue
            # move the measurement to the keyframe with the current relative pose (small)
            off = r['offset_m'] + (start[r['frame']][:3, 3] - start[kf][:3, 3]) @ up
            g.add_height(kf, off, up, a.height_sigma, surface)
    counts = {s_: sum(1 for it in g.height if it[1] == s_) for s_ in ('ceiling', 'floor')}
    print(f'{len(g.poses)} keyframes, {len(g.edges)} edges ({used} loops), {len(g.tilt)} tilt factors, height factors {counts}; components {len(g.components())}', flush=True)
    def levels(poses, surface):
        return np.array([poses[it[0]][:3, 3] @ v[1] + v[0] for it, v in g.height.items() if it[1] == surface])
    surfaces = [s_ for s_, n_ in counts.items() if n_]
    height_before = {s_: levels(g.poses, s_) for s_ in surfaces}
    history = []
    for outer in range(4 if g.height else 1):
        for s_ in surfaces: g.height_level[s_] = float(np.median(levels(g.poses, s_)))
        history += g.optimize()
    height_after = {s_: levels(g.poses, s_) for s_ in surfaces}
    rows = []
    for number, seg in segments.items():
        anchor = None
        for f, pose in zip(seg['ids'], seg['poses']):
            if f not in start: continue
            if f in g.poses: anchor = f
            if anchor is None: continue
            rows.append((f, 0, number, (g.poses[anchor] @ relative(vo[anchor], pose))[:3].ravel()))  # output holds one map: component 0
    rows.sort(key=lambda r: r[0])
    out = a.output / 'loop_closure'; out.mkdir(parents=True, exist_ok=True)
    with (out / 'optimized_poses.csv').open('w') as stream:
        stream.write('source_frame_id,component,vo_segment,' + ','.join(f'r{i}{j}' if j < 3 else f't{i}' for i in range(3) for j in range(4)) + '\n')
        for f, c, n, v in rows: stream.write(f'{f},{c},{n},' + ','.join(f'{x:.6f}' for x in v) + '\n')
    _, ids2, poses2 = load_component(out / 'optimized_poses.csv', 0)
    pairs2 = gravity_pairs(ids2, poses2, times, imu_t, imu_q)
    R2 = np.array([q_[1] for q_ in pairs2]); g2 = np.array([X @ q_[2] for q_ in pairs2])
    angle_after = np.degrees(np.arccos(np.clip(np.sum(np.einsum('nji,j->ni', R2, up) * g2, 1), -1, 1)))
    loop_after = [edge_error(g.poses[e['i']], g.poses[e['j']], e['z']) for e in g.edges if e['kind'] == 'loop']
    summary = dict(extrinsic=str(a.extrinsic) if a.extrinsic else 'fitted to visual poses', keyframes=len(g.poses), loops=used, tilt_factors=len(g.tilt), tilt_sigma_deg=a.tilt_sigma_deg,
                   tilt_disagreement_before_deg=dict(median=float(np.median(angle_before)), p90=float(np.percentile(angle_before, 90))),
                   tilt_disagreement_after_deg=dict(median=float(np.median(angle_after)), p90=float(np.percentile(angle_after, 90))),
                   loop_error_after=dict(rotation_deg_median=float(np.degrees(np.median([np.linalg.norm(v[:3]) for v in loop_after]))),
                                         translation_m_median=float(np.median([np.linalg.norm(v[3:]) for v in loop_after]))),
                   cost_history=[float(h) for h in history], posed_frames=len(rows),
                   height_factors=counts,
                   level_spread_before_m={s_: dict(iqr=float(np.subtract(*np.percentile(v_, [75, 25]))), range=float(np.ptp(v_))) for s_, v_ in height_before.items()},
                   level_spread_after_m={s_: dict(iqr=float(np.subtract(*np.percentile(v_, [75, 25]))), range=float(np.ptp(v_))) for s_, v_ in height_after.items()},
                   floor_to_ceiling_m=float(g.height_level['ceiling'] - g.height_level['floor']) if len(surfaces) == 2 else None,
                   note='Visual pose graph plus IMU tilt priors and, if given, a common ceiling height for frames that see the ceiling. Heading from vision only.')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'cost_history'}, indent=1))


if __name__ == '__main__':
    main()
