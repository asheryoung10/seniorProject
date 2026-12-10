"""Per frame: normal of a single-frame floor/ceiling plane (depth only, no poses) versus the IMU vertical
in the same camera frame (camera-to-IMU rotation fitted by imu_tilt_check.py). An angle that is the same
sign for floors and ceilings points to the IMU/extrinsic; a floor-vs-ceiling difference points to depth."""
import csv, sys
import cv2, numpy as np
from common import *
from fuse_room import MATCHERS
from imu_tilt_check import load_imu, gravity_pairs, fit, quat_to_matrix
from build_global_map import load_component
B = OUT.parent / 'bedroom_v2'; cal = Path(sys.argv[1]) if len(sys.argv) > 1 else B / 'calibration_field_bed'; R = BEDROOM.parent
_, ids, P = load_component(B / 'vo_level/loop_closure/optimized_poses.csv', 0)
times = {int(Path(r[1]).stem): int(r[0]) for r in csv.reader(open(R / 'stereo_export/timestamps.csv'))}
t, q = load_imu(R / 'quaternion.csv'); X, up_map, _ = fit(gravity_pairs(ids, P, times, t, q))
s = open_session(BEDROOM, cal); idx = frame_index(s); st = Stereo(s, cal, max_depth=6, num_disp=112, **MATCHERS['A']); k = s.intrinsic
cases = [(430, 'floor', [(130, 250), (560, 220), (600, 330), (100, 340)]), (413, 'floor', [(100, 260), (600, 260), (600, 340), (100, 340)]),
         (793, 'ceiling', [(60, 5), (600, 5), (600, 60), (60, 90)]), (826, 'ceiling', [(80, 5), (600, 5), (600, 50), (80, 50)]),
         (1123, 'ceiling', [(120, 5), (600, 5), (600, 45), (120, 70)]), (232, 'ceiling', [(100, 5), (600, 5), (600, 40), (100, 60)])]
for f, kind, poly in cases:
    z = st.depth(*s.read_pair(idx[f])); m = np.zeros(z.shape, np.uint8); cv2.fillPoly(m, [np.int32(poly)], 1)
    v, u = np.nonzero(m & np.isfinite(z)); Z = z[v, u]; pts = np.c_[(u - k[0, 2]) * Z / k[0, 0], (v - k[1, 2]) * Z / k[1, 1], Z]
    cl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)); model, inl = cl.segment_plane(.03, 3, 2000); n = np.array(model[:3]); n /= np.linalg.norm(n)
    kk = int(np.argmin(np.abs(t - times[f]))); g = X @ (quat_to_matrix(q[kk]).T @ [0, 0, 1.])
    ang = np.degrees(np.arccos(min(1, abs(n @ g))))
    # signed components of the disagreement along camera x (roll-like) and along the viewing direction (pitch-like)
    nn = n * np.sign(n @ g); d = nn - g
    print(f'frame {f:5d} {kind:8s} points {len(inl):6d}  angle to IMU vertical {ang:5.1f} deg   (diff x {d[0]:+.3f}, y {d[1]:+.3f}, z {d[2]:+.3f})')
