"""Project contrast-adjusted images onto observed mesh vertices with depth checks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from dense_depth import DenseStereo, rectified_valid_mask
from export_session import ExportPlaybackSession
from run_room_surface import consistent_stereo_depth


def depth_supported_pixels(points, intrinsic, depth, minimum_tolerance=.05):
    """Select projected vertices supported by the depth image in this camera."""
    visible = np.flatnonzero(np.isfinite(points).all(axis=1) & (points[:, 2] > .25))
    view = points[visible]
    uv = (view @ intrinsic.T)[:, :2] / view[:, 2, None]
    h, w = depth.shape
    inside = (uv[:, 0] >= 2) & (uv[:, 0] < w-3) & (uv[:, 1] >= 2) & (uv[:, 1] < h-3)
    visible = visible[inside]
    x, y = np.rint(uv[inside]).astype(int).T
    sample = depth[y, x]
    z = points[visible, 2]
    error = np.abs(sample - z)
    tolerance = np.maximum(minimum_tolerance, .035 * z)
    keep = np.isfinite(sample) & (error <= tolerance)
    return visible[keep], x[keep], y[keep], (error / tolerance)[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--frame-step', type=int, default=4)
    args = parser.parse_args()
    if args.frame_step < 1:
        parser.error('Frame step must be positive')
    folder = args.surface_dir
    meta = json.loads((folder / 'summary.json').read_text())
    session = ExportPlaybackSession(meta['recording'], meta['calibration'])
    poses = np.loadtxt(folder / 'poses.txt', ndmin=2).reshape(-1, 3, 4)
    ids = np.loadtxt(folder / 'frame_ids.txt', dtype=int, ndmin=1)
    index = {int(p[1].stem): i for i,p in enumerate(session.pairs)}
    opts = dict(num_disparities=meta['num_disparities'],max_depth_m=meta['max_depth_m'])
    stereo = DenseStereo(session.pl,session.pr,rectified_valid_mask(*session.maps[0],session.size),**opts)
    pr = session.pr.copy(); pr[0,3] *= -1
    reverse = DenseStereo(session.pl,pr,rectified_valid_mask(*session.maps[1],session.size),**opts)
    mesh = o3d.io.read_triangle_mesh(str(folder / 'mesh.ply'))
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        parser.error('A colored measured mesh is required')
    mesh.compute_vertex_normals()
    points = np.asarray(mesh.vertices); normals = np.asarray(mesh.vertex_normals)
    # Retain fused intensities where no sufficiently close view supports reprojection.
    color = np.asarray(mesh.vertex_colors).copy()
    best = np.zeros(len(points))
    clahe = cv2.createCLAHE(2.,(8,8))
    for frame, pose in zip(ids[::args.frame_step],poses[::args.frame_step]):
        left,right = session.read_pair(index[int(frame)])
        depth = consistent_stereo_depth(stereo.depth(left,right),reverse.depth(right,left),-session.pr[0,3],1.5)
        displacement = points - pose[:3,3]
        camera = displacement @ pose[:3,:3]
        valid,x,y,error = depth_supported_pixels(camera,session.intrinsic,depth)
        rays = displacement[valid]
        cos = np.abs(np.einsum('ij,ij->i',rays,normals[valid])) / np.maximum(np.linalg.norm(rays,axis=1),1e-9)
        score = (1-error) * np.maximum(cos-.1,0) / camera[valid,2]
        update = score > best[valid]
        selected = valid[update]
        best[selected] = score[update]
        color[selected] = clahe.apply(left)[y[update],x[update],None] / 255.
    mesh.vertex_colors = o3d.utility.Vector3dVector(color)
    args.output.mkdir(parents=True,exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(args.output/'mesh.ply'),mesh):
        raise RuntimeError('Cannot write photo-colored mesh')
    np.savetxt(args.output/'frame_ids.txt',ids,fmt='%d')
    np.savetxt(args.output/'poses.txt',poses.reshape(-1,12))
    meta.update(source_mesh=str(folder/'mesh.ply'),photo_vertices=int(np.count_nonzero(best)),
                photo_frame_step=args.frame_step,note='Same measured TSDF geometry, re-colored with depth-consistent image projections; scale unvalidated.')
    (args.output/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Colorized',np.count_nonzero(best),'of',len(points),'vertices',flush=True)


if __name__=='__main__':
    main()
