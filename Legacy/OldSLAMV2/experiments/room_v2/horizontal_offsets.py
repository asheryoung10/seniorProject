"""Per keyframe: offset of the dominant floor/ceiling plane from the camera along the map vertical.

The offset needs only the camera's tilt (already IMU-levelled) and its own stereo depth, not its position,
so it is a measurement of how far the camera was below the ceiling / above the floor. level_pose_graph.py
--height-planes uses these to make all frames agree on one ceiling height and one floor height.

    python3 experiments/room_v2/horizontal_offsets.py VO_DIR CALIBRATION OUT.json [--step 2]"""
import argparse, json
import numpy as np
from common import *
from fuse_room import MATCHERS
from build_global_map import load_component


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('vo', type=Path); p.add_argument('calibration', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--step', type=int, default=2); p.add_argument('--data-root', default=str(BEDROOM))
    a = p.parse_args()
    _, ids, P = load_component(a.vo / 'loop_closure/optimized_poses.csv', 0)
    up = -P[:, :3, 1].mean(0); up /= np.linalg.norm(up)
    s = open_session(a.data_root, a.calibration); idx = frame_index(s); st = Stereo(s, a.calibration, max_depth=5, num_disp=112, **MATCHERS['A']); k = s.intrinsic
    v, u = np.mgrid[0:400:3, 0:640:3]; rows = []
    for n, (f, pose) in enumerate(zip(ids[::a.step], P[::a.step])):
        Z = st.depth(*s.read_pair(idx[int(f)]))[v, u]; ok = np.isfinite(Z)
        if ok.sum() < 2000: continue
        cam = np.c_[(u[ok] - k[0, 2]) * Z[ok] / k[0, 0], (v[ok] - k[1, 2]) * Z[ok] / k[1, 1], Z[ok]]
        rel = cam @ pose[:3, :3].T  # camera-centred, map-oriented
        cl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rel)); cl.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(16))
        nr = np.asarray(cl.normals); hz = np.abs(nr @ up) > np.cos(np.radians(20))
        if hz.sum() < 1000: continue
        sub = cl.select_by_index(np.flatnonzero(hz)); found = []
        for _ in range(3):  # several horizontal planes per frame: floor, bed, desk, ceiling
            if len(sub.points) < 600: break
            model, inl = sub.segment_plane(.03, 3, 1500); nn = np.array(model[:3]); nn /= np.linalg.norm(nn)
            if len(inl) < 600: break
            pts = np.asarray(sub.points)[inl]
            if abs(nn @ up) >= np.cos(np.radians(10)): found.append((float(np.median(pts @ up)), len(inl)))
            sub = sub.select_by_index(inl, invert=True)
        if not found: continue
        ceil = [x for x in found if x[0] > .3]; low = [x for x in found if x[0] < -.3]
        if ceil: c = max(ceil); rows.append(dict(frame=int(f), offset_m=c[0], kind='ceiling', points=c[1]))
        if low: l_ = min(low); rows.append(dict(frame=int(f), offset_m=l_[0], kind='lowest_horizontal', points=l_[1]))
        if n % 100 == 0: print(f'{n}/{len(ids[::a.step])}', flush=True)
    a.output.write_text(json.dumps(dict(vo=str(a.vo), up=up.tolist(), planes=rows), indent=1) + '\n')
    for kind in ('ceiling', 'lowest_horizontal'):
        off = np.array([r['offset_m'] for r in rows if r['kind'] == kind]); hist, e = np.histogram(off, bins=np.arange(-2, 1.5, .1))
        print(kind, len(off), 'frames; offset histogram (10 cm bins from -2.0 m):', hist.tolist())


if __name__ == '__main__':
    main()
