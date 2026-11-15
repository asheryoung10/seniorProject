"""Compare the gravity direction implied by the visual poses with the IMU orientation log.

The IMU quaternion gives the sensor's attitude; its world z axis is taken as vertical. The fixed
camera-to-IMU rotation X and the vertical direction of the visual map are unknown and fitted (alternating
Wahba / mean updates). What remains is the per-frame angle between the two gravity estimates. A small,
constant residual means the visual map is level everywhere; a residual that changes along the trajectory
means the map tilts (bends) relative to gravity. Only tilt is compared (IMU heading is not used).

    python3 experiments/room_v2/imu_tilt_check.py POSES_CSV RECORDING_DIR [--component 0] [--fit-first N]
"""
import argparse, csv, json
import numpy as np
from common import *
from build_global_map import load_component


def load_imu(path):
    rows = np.loadtxt(path, delimiter=',', skiprows=1)
    t, q = rows[:, 0].astype(np.int64), rows[:, 1:5]
    return t, q / np.linalg.norm(q, axis=1, keepdims=True)


def quat_to_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gravity_pairs(ids, poses, frame_times, imu_t, imu_q, max_dt_ns=30_000_000):
    """(frame, vertical in camera frame from the visual pose's rows later, IMU world-z in IMU frame)."""
    out = []
    for f, p in zip(ids, poses):
        t = frame_times[int(f)]; k = int(np.argmin(np.abs(imu_t - t)))
        if abs(imu_t[k] - t) > max_dt_ns: continue
        out.append((int(f), p[:3, :3], quat_to_matrix(imu_q[k]).T @ np.array([0, 0, 1.])))
    return out


def fit(pairs, iterations=50):
    R = np.array([p[1] for p in pairs]); z_imu = np.array([p[2] for p in pairs])
    up = -R[:, :, 1].mean(0); up /= np.linalg.norm(up)  # camera -y on average
    X = np.eye(3)
    for _ in range(iterations):
        g_cam_vo = np.einsum('nji,j->ni', R, up)          # R^T up: vertical in each camera frame
        H = z_imu.T @ g_cam_vo                              # Wahba: find X with X @ z_imu ~ g_cam_vo
        u, _, vt = np.linalg.svd(H); d = np.sign(np.linalg.det(vt.T @ u.T))
        X = vt.T @ np.diag([1, 1, d]) @ u.T
        g_cam_imu = z_imu @ X.T
        up = np.einsum('nij,nj->i', R, g_cam_imu); up /= np.linalg.norm(up)
    g_cam_vo = np.einsum('nji,j->ni', R, up); g_cam_imu = z_imu @ X.T
    angle = np.degrees(np.arccos(np.clip(np.sum(g_cam_vo * g_cam_imu, 1), -1, 1)))
    return X, up, angle


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('poses_csv', type=Path); p.add_argument('recording', type=Path)
    p.add_argument('--component', type=int, default=0); p.add_argument('--output', type=Path)
    a = p.parse_args()
    _, ids, poses = load_component(a.poses_csv, a.component)
    times = {}
    with open(a.recording / 'stereo_export/timestamps.csv') as stream:
        for row in csv.reader(stream): times[int(Path(row[1]).stem)] = int(row[0])
    imu_t, imu_q = load_imu(a.recording / 'quaternion.csv')
    pairs = gravity_pairs(ids, poses, times, imu_t, imu_q)
    X, up, angle = fit(pairs)
    frames = np.array([q[0] for q in pairs])
    report = dict(frames=len(pairs), residual_deg_median=float(np.median(angle)), residual_deg_p90=float(np.percentile(angle, 90)),
                  camera_to_imu_rotation=X.tolist(), map_up=up.tolist(), by_frame_block=[])
    edges = np.linspace(frames.min(), frames.max() + 1, 11)
    for lo, hi in zip(edges, edges[1:]):
        m = (frames >= lo) & (frames < hi)
        if m.sum(): report['by_frame_block'].append(dict(first=int(lo), last=int(hi) - 1, frames=int(m.sum()), median_deg=float(np.median(angle[m]))))
    print(f"{len(pairs)} frames; tilt disagreement median {report['residual_deg_median']:.2f} deg, p90 {report['residual_deg_p90']:.2f} deg")
    for b in report['by_frame_block']: print(f"   frames {b['first']:5d}-{b['last']:5d}  n={b['frames']:4d}  median {b['median_deg']:5.2f} deg")
    if a.output: a.output.write_text(json.dumps(dict(report, per_frame=dict(zip(frames.tolist(), angle.tolist()))), indent=2) + '\n')


if __name__ == '__main__':
    main()
