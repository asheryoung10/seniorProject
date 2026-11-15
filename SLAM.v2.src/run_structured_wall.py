"""Fit bounded planar patches to manually marked regions of a posed stereo frame."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


def project(points, pose, rotation, intrinsic, distortion):
    rect = (points - pose[:3, 3]) @ pose[:3, :3]
    camera = rect @ rotation
    pixels = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), intrinsic, distortion)[0][:, 0]
    return pixels, camera


def sample_mask(mask, pixels, z):
    h, w = mask.shape
    good = (z > .05) & np.isfinite(pixels).all(axis=1)
    good &= (pixels[:, 0] >= 0) & (pixels[:, 0] < w-1) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h-1)
    hits = np.flatnonzero(good)
    x, y = np.rint(pixels[hits]).astype(int).T
    return hits[mask[y, x] != 0]


def fit_patch(camera, pixels, region, image, intrinsic, distortion, tolerance, radius):
    mask = np.zeros(image.shape, np.uint8)
    cv2.fillPoly(mask, [np.asarray(region['polygon'], np.int32)], 1)
    candidates = sample_mask(mask, pixels, camera[:, 2])
    result = dict(name=region['name'], candidates=len(candidates))
    if len(candidates) < 80:
        return None, None, None, dict(result, status='insufficient depth points')
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(camera[candidates]))
    plane, inliers = cloud.segment_plane(distance_threshold=tolerance, ransac_n=3, num_iterations=1000)
    inliers = candidates[inliers]
    residual = np.abs(camera[inliers] @ plane[:3] + plane[3])
    xy = np.rint(pixels[inliers]).astype(int)
    tiles = len(np.unique(xy // 24, axis=0))
    result.update(inliers=len(inliers), inlier_fraction=len(inliers)/len(candidates),
                  support_tiles=tiles, median_residual_m=float(np.median(residual)) if len(residual) else None)
    if len(inliers) < 80 or len(inliers) < .45 * len(candidates) or tiles < 5:
        return None, None, None, dict(result, status='weak or spatially narrow plane support')
    support = np.ones(image.shape, np.uint8)
    support[xy[:, 1], xy[:, 0]] = 0
    fill = (mask != 0) & (cv2.distanceTransform(support, cv2.DIST_L2, 5) <= radius)
    # Keep a gridded footprint so holes and manually excluded openings cannot be spanned.
    stride = 3
    y, x = np.mgrid[0:image.shape[0]:stride, 0:image.shape[1]:stride]
    uv = np.column_stack((x.ravel(), y.ravel()))
    rays = cv2.undistortPoints(uv.astype(float).reshape(-1, 1, 2), intrinsic, distortion).reshape(-1, 2)
    rays = np.column_stack((rays, np.ones(len(rays))))
    with np.errstate(divide='ignore', invalid='ignore'):
        z = -plane[3] / (rays @ plane[:3])
    valid = (fill[y, x].ravel() & np.isfinite(z) & (z > .25) & (z < 6.))
    idx = np.arange(len(uv)).reshape(x.shape)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    # Check the whole image cell, not just its corners, for narrow cutouts.
    cell = cv2.erode(fill.astype(np.uint8), np.ones((stride+1, stride+1), np.uint8),
                     anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0)[y[:-1, :-1], x[:-1, :-1]] != 0
    cell &= valid[a] & valid[b] & valid[c] & valid[d]
    triangles = np.vstack((np.column_stack((a[cell], c[cell], b[cell])), np.column_stack((b[cell], c[cell], d[cell]))))
    if not len(triangles):
        return None, None, None, dict(result, status='no valid bounded surface')
    vertices, inverse = np.unique(triangles, return_inverse=True)
    model = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(rays[vertices] * z[vertices, None]),
                                     o3d.utility.Vector3iVector(inverse.reshape(-1, 3)))
    grey = image[uv[vertices, 1], uv[vertices, 0]] / 255.
    model.vertex_colors = o3d.utility.Vector3dVector(np.repeat(grey[:, None], 3, axis=1))
    coverage = np.zeros_like(mask)
    for yy, xx in zip(y[:-1, :-1][cell], x[:-1, :-1][cell]):
        coverage[yy:yy+stride+1, xx:xx+stride+1] = 1
    return model, plane, coverage, dict(result, status='fitted', triangles=len(triangles),
                                        modelled_fraction=float(coverage.sum()/mask.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data-root', 'calibration', 'fusion-dir', 'regions', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--plane-tolerance', type=float, default=.04)
    parser.add_argument('--support-radius', type=float, default=58.)
    args = parser.parse_args()
    if not 0 < args.plane_tolerance < .15 or not 0 < args.support_radius <= 120:
        parser.error('Use positive, bounded plane tolerance and image support radius')
    spec = json.loads(args.regions.read_text())
    model = json.loads(args.calibration.read_text())
    frame = int(spec['frame'])
    ids = np.loadtxt(args.fusion_dir / 'frame_ids.txt', dtype=int, ndmin=1)
    where = np.flatnonzero(ids == frame)
    if not len(where):
        parser.error(f'Frame {frame} was not fused')
    pose = np.eye(4)
    pose[:3] = np.loadtxt(args.fusion_dir / 'poses.txt', ndmin=2)[where[0]].reshape(3, 4)
    raw = cv2.imread(str(args.data_root / 'left' / f'{frame}.png'), 0)
    if raw is None or tuple(raw.shape[::-1]) != tuple(model['image_size']):
        parser.error('Reference image missing or not at calibrated resolution')
    k, d, rect = (np.asarray(model[key], float) for key in ('K_left', 'D_left', 'R_rect_left'))
    raw_view = cv2.createCLAHE(1.8, (8, 8)).apply(raw)
    cloud = o3d.io.read_point_cloud(str(args.fusion_dir / 'cloud.ply'))
    observed = o3d.io.read_triangle_mesh(str(args.fusion_dir / 'mesh.ply'))
    if not cloud.has_points() or not observed.has_triangles():
        parser.error('Fusion must contain a point cloud and mesh')
    pix, camera = project(np.asarray(cloud.points), pose, rect, k, d)
    centers = np.asarray(observed.vertices)[np.asarray(observed.triangles)].mean(axis=1)
    face_pix, face_camera = project(centers, pose, rect, k, d)
    replace = np.zeros(len(centers), bool)
    patches = o3d.geometry.TriangleMesh()
    reports = []
    coverage = np.zeros(raw.shape, np.uint8)
    o3d.utility.random.seed(0)
    for region in spec['regions']:
        patch, plane, mask, report = fit_patch(camera, pix, region, raw_view, k, d,
                                                args.plane_tolerance, args.support_radius)
        reports.append(report)
        print(json.dumps(report), flush=True)
        if patch is None:
            continue
        coverage |= mask
        face_ids = sample_mask(mask, face_pix, face_camera[:, 2])
        near = np.abs(face_camera[face_ids] @ plane[:3] + plane[3]) <= 2 * args.plane_tolerance
        replace[face_ids[near]] = True
        transform = pose.copy()
        transform[:3, :3] = pose[:3, :3] @ rect
        patches += patch.transform(transform)
    if not patches.has_triangles():
        raise SystemExit('No planar patch had enough measured support')
    observed.remove_triangles_by_mask(replace)
    observed.remove_unreferenced_vertices()
    observed.compute_vertex_normals()
    patches.compute_vertex_normals()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, mesh in [('measured_remainder.ply', observed), ('inferred_planes.ply', patches),
                       ('mesh.ply', observed + patches)]:
        if not o3d.io.write_triangle_mesh(str(args.output / name), mesh):
            raise RuntimeError(f'Cannot write {name}')
    if not cv2.imwrite(str(args.output / 'inferred_mask.png'), coverage * 255):
        raise RuntimeError('Cannot write inferred coverage mask')
    np.savetxt(args.output / 'poses.txt', pose[:3].reshape(1, 12))
    np.savetxt(args.output / 'frame_ids.txt', [frame], fmt='%d')
    args.output.joinpath('summary.json').write_text(json.dumps(dict(
        frame=frame, regions=reports, fitted_triangles=len(patches.triangles),
        reference=str(args.data_root / 'left' / f'{frame}.png'),
        calibration=str(args.calibration), fusion=str(args.fusion_dir),
        note='Manually marked, photo-colored planar approximation. Unverified metric scale; not measured depth for every filled pixel.'), indent=2) + '\n')


if __name__ == '__main__':
    main()
