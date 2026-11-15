"""Build one point-cloud map from every posed frame of a pose set, coloured by height.

    python3 src/build_global_map.py --data-root "/Users/kyuwonhwang/Downloads/stereo_export 3" \
        --calibration-dir results/stereo_export_3_refined --poses-dir results/stereo_export_3_orbslam3

--poses-dir is a folder with segment_NNN/ (frame_ids.txt, estimated_poses.txt = T_world_left
3x4 rows), written by run_orbslam3_export.py or run_stereo_export_vo.py --recovery. If
run_loop_closure.py has joined segments (<poses-dir>/loop_closure/optimized_poses.csv),
the largest connected component is used (or --component); otherwise one segment
(default: the one with most frames). Unconnected parts have unrelated origins and are
never put into one map.

Per frame: SGBM depth of the rectified left camera (dense_depth.DenseStereo), with the
same disparity-offset correction as the poses (read from <poses-dir>/summary.json),
depth-discontinuity pixels removed (flying points between foreground and background),
then back-projected with the frame's pose. All points go into a voxel grid that keeps,
per voxel, the mean position, the mean intensity and the number of distinct frames that
saw it. Voxels seen by fewer than --min-views frames are dropped: single-frame stereo
noise rarely lands in the same voxel twice, real surfaces do. A statistical outlier
filter then removes isolated voxels.

Up direction (for the height colours): the mean camera "up" (-Y; the images are upright),
replaced by the normal of the camera path's best-fit plane when the path is clearly 2D
and agrees within 15 degrees. This is an estimate, not gravity (no IMU in these recordings).

Outputs in <poses-dir>/global_map/: map_height.ply (height colours), map_intensity.ply,
camera_path.ply, views.png (offscreen renders) and summary.json. No ground truth: the
map inherits calibration depth bias and pose error.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from dense_depth import DenseStereo, depth_to_points, rectified_valid_mask, shift_right_image
from export_session import ExportPlaybackSession
from run_tsdf_fusion import load_segment

_OFFSET = 1 << 20


class VoxelAccumulator:
    """Mean position/intensity and distinct-frame count per voxel (memory grows with map size)."""

    def __init__(self, voxel_m, flush_rows=3_000_000):
        self.voxel_m, self.flush_rows = float(voxel_m), flush_rows
        self.keys = np.empty(0, np.int64)
        self.sums = np.empty((0, 4))
        self.counts = np.empty(0)
        self.views = np.empty(0)
        self.pending, self.pending_rows = [], 0

    def keys_of(self, points):
        index = np.floor(np.asarray(points) / self.voxel_m).astype(np.int64) + _OFFSET
        if index.size and (index.min() < 0 or index.max() >= 2 * _OFFSET):
            raise ValueError('Point outside the voxel key range')
        return (index[:, 0] << 42) | (index[:, 1] << 21) | index[:, 2]

    def add(self, points, intensities):
        if not len(points):
            return
        unique, inverse = np.unique(self.keys_of(points), return_inverse=True)
        values = np.column_stack([points, intensities])
        sums = np.column_stack([np.bincount(inverse, values[:, c], len(unique)) for c in range(4)])
        self.pending.append((unique, sums, np.bincount(inverse, minlength=len(unique)).astype(float),
                             np.ones(len(unique))))
        self.pending_rows += len(unique)
        if self.pending_rows > self.flush_rows:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        keys = np.concatenate([self.keys] + [p[0] for p in self.pending])
        unique, inverse = np.unique(keys, return_inverse=True)
        sums = np.vstack([self.sums] + [p[1] for p in self.pending])
        counts = np.concatenate([self.counts] + [p[2] for p in self.pending])
        views = np.concatenate([self.views] + [p[3] for p in self.pending])
        self.keys = unique
        self.sums = np.column_stack([np.bincount(inverse, sums[:, c], len(unique)) for c in range(4)])
        self.counts = np.bincount(inverse, counts, len(unique))
        self.views = np.bincount(inverse, views, len(unique))
        self.pending, self.pending_rows = [], 0

    def result(self, min_views):
        """(mean points, mean intensities, views) of voxels seen by >= min_views frames."""
        self.flush()
        keep = self.views >= min_views
        means = self.sums[keep] / self.counts[keep, None]
        return means[:, :3], means[:, 3], self.views[keep]


def load_component(csv_path, component=None):
    """(label, frame ids, 4x4 poses) of one component of run_loop_closure.py's optimized poses."""
    with open(csv_path, newline='') as stream:
        rows = list(csv.DictReader(stream))  # vo_segment holds numbers or 'relocalized'
    if component is None:
        values, counts = np.unique([int(r['component']) for r in rows], return_counts=True)
        component = int(values[np.argmax(counts)])
    rows = sorted((r for r in rows if int(r['component']) == component), key=lambda r: int(r['source_frame_id']))
    if not rows:
        raise ValueError(f'No component {component} in {csv_path}')
    names = ['r00', 'r01', 'r02', 't0', 'r10', 'r11', 'r12', 't1', 'r20', 'r21', 'r22', 't2']
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3] = np.array([[float(r[n]) for n in names] for r in rows]).reshape(-1, 3, 4)
    return (f'loop-closure component {component}', np.array([int(r['source_frame_id']) for r in rows]), poses)


def remove_depth_edges(depth, relative=0.05):
    """NaN where the 3x3 neighbourhood spans more than `relative` of the depth (flying pixels)."""
    valid = np.isfinite(depth)
    kernel = np.ones((3, 3), np.uint8)
    high = cv2.dilate(np.where(valid, depth, 0).astype(np.float32), kernel)
    low = cv2.erode(np.where(valid, depth, 1e6).astype(np.float32), kernel)
    cleaned = depth.copy()
    with np.errstate(invalid='ignore'):
        cleaned[(high - low) > relative * depth] = np.nan
    return cleaned


def up_direction(poses, max_angle_deg=15.0, min_planarity=.05):
    """Unit 'up' vector in world coordinates and how it was chosen (see module docstring)."""
    camera_up = -poses[:, :3, 1].mean(axis=0)
    camera_up /= np.linalg.norm(camera_up)
    centres = poses[:, :3, 3] - poses[:, :3, 3].mean(axis=0)
    values, vectors = np.linalg.eigh(centres.T @ centres / max(len(centres), 1))
    normal = vectors[:, 0] * np.sign(vectors[:, 0] @ camera_up or 1)
    angle = float(np.degrees(np.arccos(np.clip(normal @ camera_up, -1, 1))))
    planar = values[2] > 0 and values[1] > min_planarity * values[2]
    if planar and angle <= max_angle_deg:
        return normal, dict(source='camera path plane normal', angle_to_camera_up_deg=angle)
    return camera_up, dict(source='mean camera up (-Y)', angle_to_path_normal_deg=angle, path_planar=bool(planar))


def level_rotation(up):
    """Rotation taking `up` to +Z (Rodrigues on the axis up x z)."""
    z = np.array([0, 0, 1.])
    axis = np.cross(up, z)
    if np.linalg.norm(axis) < 1e-9:
        return np.eye(3) if up @ z > 0 else np.diag([1, -1, -1.])
    angle = np.arccos(np.clip(up @ z, -1, 1))
    return cv2.Rodrigues(axis / np.linalg.norm(axis) * angle)[0]


def height_colours(heights, low=None, high=None):
    """TURBO colours (low = blue, high = red) between the 2nd and 98th height percentiles."""
    low = np.percentile(heights, 2) if low is None else low
    high = np.percentile(heights, 98) if high is None else high
    scaled = (255 * np.clip((heights - low) / max(high - low, 1e-6), 0, 1)).astype(np.uint8)
    rgb = cv2.applyColorMap(scaled.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
    return rgb / 255.0, (float(low), float(high))


def fuse_frames(session, frame_ids, poses, args, disparity_offset_px):
    stereo = DenseStereo(session.pl, session.pr, rectified_valid_mask(*session.maps[0], session.size),
                         num_disparities=args.num_disparities, max_depth_m=args.max_depth)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    index_of = {int(p[1].stem): i for i, p in enumerate(session.pairs)}
    voxels = VoxelAccumulator(args.voxel)
    valid_fractions = []
    for number, (frame, pose) in enumerate(zip(frame_ids[::args.frame_step], poses[::args.frame_step])):
        left, right = session.read_pair(index_of[int(frame)])
        depth = stereo.depth(left, shift_right_image(right, disparity_offset_px))
        valid_fractions.append(float(np.isfinite(depth).mean()))
        depth = remove_depth_edges(depth, args.edge_relative)
        points, intensities = depth_to_points(depth, clahe.apply(left), session.intrinsic, args.pixel_stride)
        voxels.add(points @ pose[:3, :3].T + pose[:3, 3], intensities)
        if number % 200 == 0:
            print(f'Fused {number + 1}/{len(frame_ids[::args.frame_step])} frames', flush=True)
    return voxels, valid_fractions


def render_views(cloud, path, output, size=(960, 600)):
    """Offscreen renders on black: oblique and top-down (map is levelled: +Z is up)."""
    import open3d.visualization.rendering as rendering
    renderer = rendering.OffscreenRenderer(*size)
    points = rendering.MaterialRecord()
    points.shader, points.point_size = 'defaultUnlit', 2.0
    line = rendering.MaterialRecord()
    line.shader, line.line_width = 'unlitLine', 2.0
    renderer.scene.add_geometry('map', cloud, points)
    renderer.scene.add_geometry('path', path, line)
    renderer.scene.set_background([0, 0, 0, 1])
    box = cloud.get_axis_aligned_bounding_box()
    centre, extent = box.get_center(), box.get_extent()
    span = float(max(extent[0], extent[1]))
    tiles = []
    for title, eye, up in [('Oblique', centre + np.array([-.55 * span, -.75 * span, .75 * span]), [0, 0, 1]),
                           ('Top-down', centre + np.array([0, 0, 1.6 * span]), [0, 1, 0])]:
        renderer.setup_camera(45.0, centre, eye, up)
        image = np.asarray(renderer.render_to_image())[:, :, ::-1].copy()
        cv2.putText(image, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (235, 235, 235), 2, cv2.LINE_AA)
        tiles.append(image)
    if not cv2.imwrite(str(output), cv2.hconcat(tiles)):
        raise RuntimeError(f'Cannot write {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--poses-dir', required=True)
    parser.add_argument('--segment', type=int, help='Use this raw segment (ignores loop closure)')
    parser.add_argument('--component', type=int, help='Loop-closure component (default: the largest)')
    parser.add_argument('--confirm-camera-setup', action='store_true')
    parser.add_argument('--disparity-offset-px', type=float,
                        help='Default: the value the poses were made with (<poses-dir>/summary.json), else 0')
    parser.add_argument('--voxel', type=float, default=.05, help='Voxel size in meters')
    parser.add_argument('--min-disparity', type=float, default=10.0,
                        help='Ignore pixels with smaller disparity (px): relative depth error ~ 0.3 px / d. '
                             'Sets the depth limit f*b/d (8.3 m for the stereo_export 3 model)')
    parser.add_argument('--max-depth', type=float, help='Depth limit in meters instead of --min-disparity')
    parser.add_argument('--num-disparities', type=int, default=64,
                        help='SGBM search range; the right-most N columns get no depth on this mirrored rig')
    parser.add_argument('--min-views', type=int, default=3, help='Distinct frames a voxel must be seen in')
    parser.add_argument('--frame-step', type=int, default=1)
    parser.add_argument('--pixel-stride', type=int, default=2)
    parser.add_argument('--edge-relative', type=float, default=.05)
    parser.add_argument('--output', help='Default: <poses-dir>/global_map')
    args = parser.parse_args()
    poses_dir = Path(args.poses_dir)
    pose_summary = json.loads((poses_dir / 'summary.json').read_text()) if (poses_dir / 'summary.json').exists() else {}
    offset = (args.disparity_offset_px if args.disparity_offset_px is not None
              else float(pose_summary.get('disparity_offset_px', 0.0)))
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    confirm_camera_setup=args.confirm_camera_setup)
    if args.max_depth is None:
        args.max_depth = abs(session.pr[0, 3]) / args.min_disparity
    optimized = poses_dir / 'loop_closure' / 'optimized_poses.csv'
    if optimized.exists() and args.segment is None:
        source, frame_ids, poses = load_component(optimized, args.component)
    else:
        folder, frame_ids, poses = load_segment(poses_dir, args.segment)
        source = f'segment {folder.name}'
    print(f'{len(frame_ids)} posed frames ({source}); disparity offset {offset:+.2f} px', flush=True)
    voxels, valid = fuse_frames(session, frame_ids, poses, args, offset)
    points, intensities, views = voxels.result(args.min_views)

    up, up_info = up_direction(poses)
    rotation = level_rotation(up)
    origin = poses[0][:3, 3]
    levelled = (points - origin) @ rotation.T
    centres = (poses[:, :3, 3] - origin) @ rotation.T
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(levelled))
    raw_count = len(cloud.points)
    cloud, kept = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    levelled, intensities, views = levelled[kept], intensities[kept], views[kept]
    colours, (low, high) = height_colours(levelled[:, 2])
    cloud.colors = o3d.utility.Vector3dVector(colours)
    grey = o3d.geometry.PointCloud(cloud.points)
    grey.colors = o3d.utility.Vector3dVector(np.repeat(np.clip(intensities / 255, 0, 1)[:, None], 3, axis=1))
    path = o3d.geometry.LineSet(o3d.utility.Vector3dVector(centres),
                                o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(centres) - 1)]))
    path.paint_uniform_color([1, 1, 1])

    output = Path(args.output) if args.output else poses_dir / 'global_map'
    output.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output / 'map_height.ply'), cloud)
    o3d.io.write_point_cloud(str(output / 'map_intensity.ply'), grey)
    o3d.io.write_line_set(str(output / 'camera_path.ply'), path)
    np.savetxt(output / 'levelling.txt', np.c_[rotation, -rotation @ origin], fmt='%.9f',
               header='3x4 [R | t]: map = R @ world + t (world = pose frame of the segment)')
    render_views(cloud, path, output / "views.png")
    extent = levelled.max(axis=0) - levelled.min(axis=0) if len(levelled) else np.zeros(3)
    summary = dict(recording=str(session.root), calibration=str(Path(args.calibration_dir).resolve()),
                   poses=str(poses_dir.resolve()), pose_source=source, pose_system=pose_summary.get('system', 'Python VO (see poses dir)'),
                   frames_posed=len(frame_ids), frames_fused=len(valid), first_frame=int(frame_ids[0]),
                   last_frame=int(frame_ids[-1]), disparity_offset_px=offset, voxel_m=args.voxel,
                   max_depth_m=args.max_depth, num_disparities=args.num_disparities, min_views=args.min_views, pixel_stride=args.pixel_stride,
                   depth_valid_fraction_median=float(np.median(valid)),
                   voxels_after_view_filter=raw_count, points=len(levelled),
                   views_median=float(np.median(views)) if len(views) else None,
                   up=up.tolist(), up_estimate=up_info, height_colour_range_m=[low, high],
                   extent_m_levelled=extent.tolist(),
                   note='No ground truth. Scale and shape inherit calibration depth bias and pose error.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
