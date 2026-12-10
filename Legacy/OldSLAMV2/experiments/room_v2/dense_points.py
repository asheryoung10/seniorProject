"""Multi-frame point cloud straight from the per-frame stereo depth (no TSDF surface extraction).

Every --step-th posed frame is back-projected (matcher E, every --stride-th pixel) with its pose; points are
merged into --voxel cells. A cell is kept when at least --min-frames different frames put depth in it, which
removes isolated mismatches but keeps sparse, noisy surfaces such as plain walls that TSDF fusion erases.
Colour = mean contrast-equalised image brightness of the samples in the cell.

    python3 experiments/room_v2/dense_points.py --data-root REC --calibration-dir CAL --surface-dir FINAL --output OUT.ply"""
import argparse, json
import cv2, numpy as np
from common import *
from fuse_room import MATCHERS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', required=True); p.add_argument('--calibration-dir', required=True, type=Path)
    p.add_argument('--surface-dir', required=True, type=Path, help='folder with poses.txt and frame_ids.txt')
    p.add_argument('--output', required=True, type=Path); p.add_argument('--step', type=int, default=2); p.add_argument('--stride', type=int, default=2)
    p.add_argument('--voxel', type=float, default=.012); p.add_argument('--min-frames', type=int, default=3); p.add_argument('--max-depth', type=float, default=4.5)
    p.add_argument('--matcher', default='E', choices=sorted(MATCHERS))
    a = p.parse_args()
    poses = load_surface(a.surface_dir); s = open_session(a.data_root, a.calibration_dir); idx = frame_index(s)
    st = Stereo(s, a.calibration_dir, max_depth=a.max_depth, num_disp=112, **MATCHERS[a.matcher]); k = s.intrinsic; clahe = cv2.createCLAHE(2., (8, 8))
    v, u = np.mgrid[0:400:a.stride, 0:640:a.stride]
    keys, grey, frame_no = [], [], []
    for n, f in enumerate(sorted(poses)[::a.step]):
        left, right = s.read_pair(idx[f]); d = st.depth(left, right)[v, u]; ok = np.isfinite(d)
        cam = np.c_[(u[ok] - k[0, 2]) * d[ok] / k[0, 0], (v[ok] - k[1, 2]) * d[ok] / k[1, 1], d[ok]]
        w = cam @ poses[f][:3, :3].T + poses[f][:3, 3]
        keys.append(np.floor(w / a.voxel).astype(np.int32)); grey.append(clahe.apply(left)[v[ok], u[ok]].astype(np.float32)); frame_no.append(np.full(ok.sum(), n, np.int32))
        if n % 100 == 0: print(f'frame {n}', flush=True)
    keys, grey, frame_no = np.concatenate(keys), np.concatenate(grey), np.concatenate(frame_no)
    cells, inv = np.unique(keys, axis=0, return_inverse=True); inv = inv.ravel()
    _, first = np.unique(np.c_[inv, frame_no], axis=0, return_index=True)  # distinct (cell, frame) pairs
    frames_per_cell = np.bincount(inv[first], minlength=len(cells))
    mean_grey = np.bincount(inv, weights=grey, minlength=len(cells)) / np.bincount(inv, minlength=len(cells))
    keep = frames_per_cell >= a.min_frames
    pts = (cells[keep] + .5) * a.voxel; g = np.clip(mean_grey[keep] / 255 * 1.4, 0, 1)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)); cloud.colors = o3d.utility.Vector3dVector(np.repeat(g[:, None], 3, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True); o3d.io.write_point_cloud(str(a.output), cloud)
    info = dict(points=int(keep.sum()), matcher=a.matcher, cells_seen_once_or_more=int(len(cells)), voxel_m=a.voxel, min_frames=a.min_frames, frames_used=int(frame_no.max() + 1), stride_px=a.stride)
    a.output.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n'); print(info)


if __name__ == '__main__':
    main()
