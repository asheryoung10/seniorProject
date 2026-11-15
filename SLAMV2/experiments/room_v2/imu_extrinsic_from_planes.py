"""Camera-to-IMU rotation from floors and ceilings seen in single frames (depth only, no camera poses).

For every --step-th frame, the largest plane in the stereo depth whose normal lies within 20 deg of the
current IMU vertical (in camera coordinates) is taken as horizontal. Its normal and the IMU world-z axis in
IMU coordinates give one vector pair; X solves the Wahba problem over all pairs (robust reweighting).
Because no visual pose enters, map bending cannot leak into X.

    python3 experiments/room_v2/imu_extrinsic_from_planes.py POSES_CSV RECORDING_DIR CALIBRATION_DIR --output X.json"""
import argparse, csv, json
import numpy as np
from common import *
from fuse_room import MATCHERS
from imu_tilt_check import load_imu, gravity_pairs, fit, quat_to_matrix
from build_global_map import load_component


def wahba(a, b, w):
    """Rotation X minimising sum w |X a - b|^2."""
    u, _, vt = np.linalg.svd((a * w[:, None]).T @ b); d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1, 1, d]) @ u.T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('poses_csv', type=Path); p.add_argument('recording', type=Path); p.add_argument('calibration', type=Path)
    p.add_argument('--step', type=int, default=6); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    _, ids, P = load_component(a.poses_csv, 0)
    times = {int(Path(r[1]).stem): int(r[0]) for r in csv.reader(open(a.recording / 'stereo_export/timestamps.csv'))}
    t, q = load_imu(a.recording / 'quaternion.csv'); X0, _, _ = fit(gravity_pairs(ids, P, times, t, q))
    s = open_session(a.recording / 'stereo_export', a.calibration); idx = frame_index(s); st = Stereo(s, a.calibration, max_depth=5, num_disp=112, **MATCHERS['A']); k = s.intrinsic
    v, u = np.mgrid[0:400:3, 0:640:3]; pairs = []
    for f in ids[::a.step]:
        kk = int(np.argmin(np.abs(t - times[int(f)])))
        if abs(t[kk] - times[int(f)]) > 30_000_000: continue
        z_imu = quat_to_matrix(q[kk]).T @ [0, 0, 1.]; g = X0 @ z_imu
        Z = st.depth(*s.read_pair(idx[int(f)]))[v, u]; ok = np.isfinite(Z)
        pts = np.c_[(u[ok] - k[0, 2]) * Z[ok] / k[0, 0], (v[ok] - k[1, 2]) * Z[ok] / k[1, 1], Z[ok]]
        if len(pts) < 2000: continue
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)); cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(16))
        nrm = np.asarray(cloud.normals); horiz = np.abs(nrm @ g) > np.cos(np.radians(20))
        if horiz.sum() < 1500: continue
        sub = cloud.select_by_index(np.flatnonzero(horiz)); model, inl = sub.segment_plane(.03, 3, 1500)
        n = np.array(model[:3]); n /= np.linalg.norm(n)
        if len(inl) < 1500 or abs(n @ g) < np.cos(np.radians(20)): continue
        pairs.append((int(f), z_imu, n * np.sign(n @ g), len(inl)))
    if len(pairs) < 3:
        rep = dict(frames_with_horizontal_plane=len(pairs), note='too few frames with a large floor/ceiling plane; axis not estimated')
        a.output.write_text(json.dumps(rep, indent=2) + '\n'); print(json.dumps(rep)); return
    A = np.array([x[1] for x in pairs]); Bv = np.array([x[2] for x in pairs]); w = np.ones(len(pairs))
    for _ in range(10):
        X = wahba(A, Bv, w); ang = np.degrees(np.arccos(np.clip(np.sum((A @ X.T) * Bv, 1), -1, 1)))
        sc = 1.4826 * np.median(ang) + 1e-3; w = np.minimum(1, 2 * sc / np.maximum(ang, 1e-6))
    before = np.degrees(np.arccos(np.clip(np.sum((A @ X0.T) * Bv, 1), -1, 1)))
    change = float(np.degrees(np.arccos(np.clip((np.trace(X @ X0.T) - 1) / 2, -1, 1))))
    half = len(pairs) // 2  # stability: fit on each half separately
    Xa, Xb = wahba(A[:half], Bv[:half], np.ones(half)), wahba(A[half:], Bv[half:], np.ones(len(pairs) - half))
    # X is only constrained through where it sends the IMU vertical; compare the halves on that
    allz = np.array([quat_to_matrix(q[int(np.argmin(np.abs(t - times[int(f)])))]).T @ [0, 0, 1.] for f in ids])
    halves = float(np.median(np.degrees(np.arccos(np.clip(np.sum((allz @ Xa.T) * (allz @ Xb.T), 1), -1, 1)))))
    rep = dict(frames_with_horizontal_plane=len(pairs), angle_plane_vs_imu_with_pose_fitted_X_deg=dict(median=float(np.median(before)), p90=float(np.percentile(before, 90))),
               angle_plane_vs_imu_with_plane_fitted_X_deg=dict(median=float(np.median(ang)), p90=float(np.percentile(ang, 90))),
               change_from_pose_fitted_X_deg=change, first_half_vs_second_half_vertical_deg=halves, camera_to_imu_rotation=X.tolist())
    a.output.write_text(json.dumps(rep, indent=2) + '\n'); print(json.dumps({k_: v_ for k_, v_ in rep.items() if k_ != 'camera_to_imu_rotation'}, indent=1))


if __name__ == '__main__':
    main()
