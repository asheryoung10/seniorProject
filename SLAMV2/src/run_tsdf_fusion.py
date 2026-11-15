"""Fuse SGBM depth maps of one VO segment into a TSDF volume and extract a mesh (Open3D).

    python3 src/run_tsdf_fusion.py --data-root "/Users/kyuwonhwang/Downloads/stereo_export 2" \
        --calibration-dir results/stereo_export_2_refined --vo-dir results/stereo_export_2_vo_klt_map

Each posed frame of the chosen segment (default: the longest) contributes its rectified
left-camera depth map (dense_depth.DenseStereo) with its own camera pose. The TSDF
stores, per voxel, a truncated signed distance to the nearest observed surface averaged
over all views, so per-frame stereo noise averages out and surfaces become thin. The
mesh is extracted with marching cubes. Colours are the CLAHE-equalised left image (for
visibility in these dark recordings), not raw intensities.

Fusion cannot fix biased depth or wrong poses: an inflated depth scale stretches the
room, and pose errors double walls. Segments are fused separately (unrelated origins).
Outputs in <vo-dir>/tsdf_segment_NNN/: mesh.ply, cloud.ply, views.png, summary.json.
`--show` opens an interactive Open3D window.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c

from dense_depth import DenseStereo, rectified_valid_mask
from export_session import ExportPlaybackSession


def load_segment(vo_dir, number=None):
    folders = sorted(Path(vo_dir).glob('segment_*'))
    if not folders:
        raise ValueError(f'No segment_NNN folders in {vo_dir}')
    counts = {f: len(np.loadtxt(f / 'frame_ids.txt', dtype=int, ndmin=1)) for f in folders}
    folder = (max(counts, key=counts.get) if number is None else Path(vo_dir) / f'segment_{number:03d}')
    poses = np.loadtxt(folder / 'estimated_poses.txt', ndmin=2).reshape(-1, 3, 4)
    full = np.tile(np.eye(4), (len(poses), 1, 1))
    full[:, :3] = poses
    return folder, np.loadtxt(folder / 'frame_ids.txt', dtype=int, ndmin=1), full


def integrate_frames(frames, intrinsic, voxel_m, max_depth_m, trunc_voxels=4.0):
    """frames: iterable of (depth in meters with NaN = invalid, grey uint8 image, T_world_camera).

    Uses Open3D's VoxelBlockGrid (tensor API): the legacy ScalableTSDFVolume returned empty
    meshes in this Open3D 0.20 macOS build even after many frames.
    """
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=('tsdf', 'weight', 'color'), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)), voxel_size=voxel_m, block_resolution=8, block_count=200000,
        device=o3c.Device('CPU:0'))
    k = o3c.Tensor(np.asarray(intrinsic, float), o3c.float64)
    for depth, grey, pose in frames:
        if not np.any(np.isfinite(depth) & (depth <= max_depth_m)):
            continue  # Open3D aborts integration when a frame touches no voxel block
        depth_mm = o3d.t.geometry.Image(o3c.Tensor((np.nan_to_num(depth, nan=0) * 1000).astype(np.uint16)))
        colour = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB))))
        extrinsic = o3c.Tensor(np.linalg.inv(pose), o3c.float64)  # world -> camera
        blocks = grid.compute_unique_block_coordinates(depth_mm, k, extrinsic, 1000.0, max_depth_m, trunc_voxels)
        grid.integrate(blocks, depth_mm, colour, k, extrinsic, 1000.0, max_depth_m, trunc_voxels)
    return grid


def fuse(session, frame_ids, poses, voxel_m, max_depth_m):
    stereo = DenseStereo(session.pl, session.pr, rectified_valid_mask(*session.maps[0], session.size),
                         max_depth_m=max_depth_m)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    index_of = {int(p[1].stem): i for i, p in enumerate(session.pairs)}
    valid_fractions = []

    def frames():
        for frame, pose in zip(frame_ids, poses):
            left, right = session.read_pair(index_of[int(frame)])
            depth = stereo.depth(left, right)
            valid_fractions.append(float(np.isfinite(depth).mean()))
            yield depth, clahe.apply(left), pose

    return integrate_frames(frames(), session.intrinsic, voxel_m, max_depth_m), valid_fractions


def render_views(mesh, poses, path, size=(800, 520)):
    """Lit renders (Open3D offscreen) from the first camera, an oblique view and from above.

    Up is the first camera's -Y (OpenCV cameras have Y pointing down). The red line is the
    estimated camera path of the segment.
    """
    import open3d.visualization.rendering as rendering
    renderer = rendering.OffscreenRenderer(*size)
    lit = rendering.MaterialRecord()
    lit.shader = 'defaultLit'
    line = rendering.MaterialRecord()
    line.shader, line.line_width = 'unlitLine', 3.0
    centres = poses[:, :3, 3]
    track = o3d.geometry.LineSet(o3d.utility.Vector3dVector(centres),
                                 o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(centres) - 1)]))
    track.paint_uniform_color([.85, .1, .1])
    renderer.scene.add_geometry('mesh', mesh, lit)
    renderer.scene.add_geometry('path', track, line)
    renderer.scene.set_background([1, 1, 1, 1])
    box = mesh.get_axis_aligned_bounding_box()
    centre, extent = box.get_center(), float(np.max(box.get_extent()))
    rotation = poses[0][:3, :3]
    up, forward = rotation @ [0, -1, 0], rotation @ [0, 0, 1]
    start = centres[0]
    views = [('From the first camera', start - .3 * forward + .2 * up, start + 3 * forward, up),
             ('Oblique, behind and above', centre - .9 * extent * forward + .7 * extent * up, centre, up),
             ('Top-down (forward is up)', centre + 1.3 * extent * up, centre, forward)]
    tiles = []
    for title, eye, target, view_up in views:
        renderer.setup_camera(60.0, target, eye, view_up)
        image = np.asarray(renderer.render_to_image())[:, :, ::-1].copy()
        cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (30, 30, 30), 2, cv2.LINE_AA)
        tiles.append(image)
    if not cv2.imwrite(str(path), cv2.hconcat(tiles)):
        raise RuntimeError(f'Cannot write {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--vo-dir', required=True)
    parser.add_argument('--segment', type=int, help='Default: the segment with most posed frames')
    parser.add_argument('--confirm-camera-setup', action='store_true')
    parser.add_argument('--voxel', type=float, default=.04, help='Voxel size in meters')
    parser.add_argument('--max-depth', type=float, default=4.0,
                        help='Ignore SGBM depth beyond this (noise grows with depth squared)')
    parser.add_argument('--min-weight', type=float, default=3.0,
                        help='Keep surfaces observed by at least this many depth maps (noise suppression)')
    parser.add_argument('--show', action='store_true', help='Open an interactive Open3D window')
    args = parser.parse_args()
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    confirm_camera_setup=args.confirm_camera_setup)
    folder, frame_ids, poses = load_segment(args.vo_dir, args.segment)
    print(f'Fusing {len(frame_ids)} frames of {folder.name}', flush=True)
    grid, valid = fuse(session, frame_ids, poses, args.voxel, args.max_depth)
    mesh = grid.extract_triangle_mesh(weight_threshold=args.min_weight).to_legacy()
    mesh.compute_vertex_normals()
    cloud = grid.extract_point_cloud(weight_threshold=args.min_weight).to_legacy()
    # Colours come back in 0-1; interpolation can overshoot slightly, which PLY clamps noisily.
    for geometry, colours in [(mesh, 'vertex_colors'), (cloud, 'colors')]:
        values = np.asarray(getattr(geometry, colours))
        if len(values):
            setattr(geometry, colours, o3d.utility.Vector3dVector(np.clip(values, 0, 1)))
    output = Path(args.vo_dir) / f'tsdf_{folder.name}'
    output.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output / 'mesh.ply'), mesh)
    o3d.io.write_point_cloud(str(output / 'cloud.ply'), cloud)
    render_views(mesh, poses, output / 'views.png')
    vertices = np.asarray(mesh.vertices)
    summary = dict(recording=str(session.root), calibration=str(Path(args.calibration_dir).resolve()),
                   segment=folder.name, frames=len(frame_ids), first_frame=int(frame_ids[0]),
                   last_frame=int(frame_ids[-1]), voxel_m=args.voxel, max_depth_m=args.max_depth,
                   min_weight=args.min_weight,
                   depth_valid_fraction_median=float(np.median(valid)),
                   mesh_vertices=len(vertices), mesh_triangles=len(mesh.triangles), cloud_points=len(cloud.points),
                   extent_m=(vertices.max(axis=0) - vertices.min(axis=0)).tolist() if len(vertices) else None,
                   note='No ground truth. Scale and shape inherit calibration depth bias and VO pose error.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    if args.show:
        o3d.visualization.draw_geometries([mesh], window_name=f'TSDF mesh {folder.name}')


if __name__ == '__main__':
    main()
