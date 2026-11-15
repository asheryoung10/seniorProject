"""TSDF fusion of one pose component with selectable stereo settings and an optional cross-view
depth agreement filter.  Output layout matches src/run_room_surface.py (mesh.ply, cloud.ply,
frame_ids.txt, poses.txt, summary.json) so src/view_room_surface.py opens it.

    python3 experiments/room_v2/fuse_room.py --calibration-dir results/ninja_room_scan_v2/calibration_offset \
        --poses-dir results/ninja_room_scan_v2/room_klt_offset --matcher E --agree 2 --output results/ninja_room_scan_v2/<name>
"""
import argparse, json
import cv2, numpy as np
from common import *
from build_global_map import load_component
from run_tsdf_fusion import integrate_frames

MATCHERS = {
    'A': dict(),
    'B': dict(mode='hh', block=7, uniqueness=5),
    'C': dict(mode='hh', block=9, uniqueness=5, blur=1.2),
    'D': dict(mode='hh', block=5, uniqueness=5, scale=.5),
    'E': dict(mode='hh', block=7, uniqueness=5, scale=.5, blur=1.0),
    'F': dict(mode='hh', block=7, uniqueness=5, scale=.25, blur=1.0),
    'G': dict(mode='hh', block=11, uniqueness=5, scale=.25, blur=1.5),
}


def agreement(depths, poses, k, offsets, tolerance):
    """Per pixel: number of other posed frames whose own depth map agrees with this frame's 3D point."""
    h, w = depths[0].shape
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    votes = []
    for i, depth in enumerate(depths):
        v, u = np.nonzero(np.isfinite(depth)); z = depth[v, u]
        world = (np.c_[(u - cx) * z / fx, (v - cy) * z / fy, z] @ poses[i][:3, :3].T) + poses[i][:3, 3]
        count = np.zeros(len(z), np.int16)
        for off in offsets:
            j = i + off
            if not 0 <= j < len(depths):
                continue
            cam = (world - poses[j][:3, 3]) @ poses[j][:3, :3]
            front = cam[:, 2] > .2
            uu = np.rint(cam[:, 0] / np.where(front, cam[:, 2], 1) * fx + cx).astype(int)
            vv = np.rint(cam[:, 1] / np.where(front, cam[:, 2], 1) * fy + cy).astype(int)
            inside = front & (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            other = np.full(len(z), np.nan); other[inside] = depths[j][vv[inside], uu[inside]]
            with np.errstate(invalid='ignore'):
                count += (np.abs(other - cam[:, 2]) <= tolerance * cam[:, 2])
        out = np.zeros(depth.shape, np.int16); out[v, u] = count; votes.append(out)
    return votes


def mesh_stats(mesh):
    labels, counts, areas = mesh.cluster_connected_triangles()
    areas = np.sort(np.asarray(areas))[::-1]
    return dict(surface_area_m2=float(areas.sum()), components=int(len(areas)),
                area_in_largest_component=float(areas[0] / areas.sum()),
                area_in_10_largest=float(areas[:10].sum() / areas.sum()),
                components_below_0p05_m2=int((areas < .05).sum()),
                area_in_components_below_0p05_m2=float(areas[areas < .05].sum() / areas.sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', default=str(ROOM)); p.add_argument('--calibration-dir', required=True)
    p.add_argument('--poses-dir', required=True, type=Path); p.add_argument('--output', required=True, type=Path)
    p.add_argument('--component', type=int); p.add_argument('--matcher', default='A', choices=sorted(MATCHERS))
    p.add_argument('--voxel', type=float, default=.035); p.add_argument('--max-depth', type=float, default=6.0)
    p.add_argument('--min-weight', type=float, default=2.0); p.add_argument('--frame-step', type=int, default=1)
    p.add_argument('--num-disparities', type=int, default=80, help='Full-resolution search range; nearest depth = f*b / this')
    p.add_argument('--agree', type=int, default=0, help='Keep depth confirmed by at least this many other frames (0 = off)')
    p.add_argument('--agree-tolerance', type=float, default=.04)
    p.add_argument('--min-component-area', type=float, default=0.0, help='Drop mesh pieces smaller than this (m^2)')
    p.add_argument('--first-frame', type=int); p.add_argument('--last-frame', type=int)
    a = p.parse_args()
    label_, ids, poses = load_component(a.poses_dir / 'loop_closure/optimized_poses.csv', a.component)
    keep = np.ones(len(ids), bool)
    if a.first_frame is not None: keep &= ids >= a.first_frame
    if a.last_frame is not None: keep &= ids <= a.last_frame
    ids, poses = ids[keep][::a.frame_step], poses[keep][::a.frame_step]
    s = open_session(a.data_root, a.calibration_dir); idx = frame_index(s)
    stereo = Stereo(s, a.calibration_dir, max_depth=a.max_depth, num_disp=a.num_disparities, **MATCHERS[a.matcher])
    clahe = cv2.createCLAHE(2., (8, 8)); depths, greys = [], []
    for n, f in enumerate(ids):
        left, right = s.read_pair(idx[int(f)])
        depths.append(stereo.depth(left, right)); greys.append(clahe.apply(left))
        if n % 100 == 0: print(f'depth {n}/{len(ids)}', flush=True)
    before = float(np.median([np.isfinite(d).mean() for d in depths]))
    if a.agree:
        votes = agreement(depths, poses, s.intrinsic, (-12, -8, -4, 4, 8, 12), a.agree_tolerance)
        depths = [np.where(v >= a.agree, d, np.nan) for d, v in zip(depths, votes)]
    used = [i for i, d in enumerate(depths) if np.isfinite(d).mean() >= .02]
    after = float(np.median([np.isfinite(depths[i]).mean() for i in used]))
    grid = integrate_frames(((depths[i], greys[i], poses[i]) for i in used), s.intrinsic, a.voxel, a.max_depth)
    mesh = grid.extract_triangle_mesh(weight_threshold=a.min_weight).to_legacy()
    labels, counts, areas = mesh.cluster_connected_triangles()
    labels, counts, areas = np.asarray(labels), np.asarray(counts), np.asarray(areas)
    mesh.remove_triangles_by_mask((counts[labels] < 30) | (areas[labels] < a.min_component_area))
    mesh.remove_unreferenced_vertices(); mesh.compute_vertex_normals()
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.asarray(mesh.vertex_colors), 0, 1))
    cloud = grid.extract_point_cloud(weight_threshold=a.min_weight).to_legacy()
    cloud.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(cloud.colors), 0, 1))
    a.output.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(a.output / 'mesh.ply'), mesh); o3d.io.write_point_cloud(str(a.output / 'cloud.ply'), cloud)
    np.savetxt(a.output / 'frame_ids.txt', ids[used], fmt='%d'); np.savetxt(a.output / 'poses.txt', poses[used][:, :3].reshape(-1, 12))
    report = dict(recording=str(s.root), calibration=str(Path(a.calibration_dir).resolve()), pose_source=f'{a.poses_dir} {label_}',
                  disparity_offset_px=stereo.shift, matcher=a.matcher, matcher_settings=stereo.cfg, frames_fused=len(used),
                  voxel_m=a.voxel, max_depth_m=a.max_depth, min_weight=a.min_weight, num_disparities=stereo.cfg['num_disp'],
                  cross_view_agreement=a.agree, agreement_tolerance=a.agree_tolerance, min_component_area_m2=a.min_component_area,
                  median_valid_depth_fraction_before_agreement=before, median_valid_depth_fraction=after,
                  mesh_vertices=len(mesh.vertices), mesh_triangles=len(mesh.triangles), **mesh_stats(mesh),
                  note='Observed surfaces only. Metric scale relies on a disparity offset fitted to one box; no ground-truth trajectory.')
    (a.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('matcher_settings',)}, indent=1))


if __name__ == '__main__':
    main()
