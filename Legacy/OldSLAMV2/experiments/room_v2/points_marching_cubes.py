"""Marching-cubes surface built directly from the multi-frame stereo points (measured_points.ply).

The TSDF mesh (fuse_room.py) is also marching cubes, but on a 4 cm grid of per-frame depth.
Here the signed distance is computed from the filtered points instead:
  1. normals from the 20 nearest points, each flipped to face its nearest recording camera;
  2. for every grid vertex within --band voxels of a point: signed distance = Gaussian-weighted mean
     of n_i . (x - p_i) over the k nearest points;
  3. vertices whose nearest point is farther than --max-gap voxels get weight 0, so marching cubes
     leaves a hole there instead of bridging it (unseen areas stay open);
  4. Open3D's marching cubes (VoxelBlockGrid.extract_triangle_mesh); vertex grey from nearby points.

    python3 experiments/room_v2/points_marching_cubes.py --dir results/bedroom_v2/final --output results/bedroom_v2/marching_cubes --voxel .02
"""
import argparse, json
from pathlib import Path

import numpy as np
import open3d as o3d
import open3d.core as o3c


class cKDTree:
    """k-nearest neighbours with Open3D's tensor search (scipy is not a project dependency)."""
    def __init__(self, pts):
        self.nns = o3c.nns.NearestNeighborSearch(o3c.Tensor(np.ascontiguousarray(pts, np.float64))); self.nns.knn_index()

    def query(self, q, k=1, workers=None):
        out_i, out_d = [], []
        for s in range(0, len(q), 500000):
            i, d2 = self.nns.knn_search(o3c.Tensor(np.ascontiguousarray(q[s:s + 500000], np.float64)), k)
            out_i.append(i.numpy()); out_d.append(np.sqrt(d2.numpy()))
        i, d = np.concatenate(out_i), np.concatenate(out_d)
        return (d[:, 0], i[:, 0]) if k == 1 else (d, i)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', type=Path, required=True, help='folder with measured_points.ply and poses.txt')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--voxel', type=float, default=.02)
    p.add_argument('--k', type=int, default=12)
    p.add_argument('--band', type=int, default=2, help='grid vertices up to this many voxels from a point get a value')
    p.add_argument('--max-gap', type=float, default=1.2, help='nearest point farther than this (voxels) -> no surface')
    p.add_argument('--min-triangles', type=int, default=200, help='drop connected pieces smaller than this')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True); v = a.voxel

    cloud = o3d.io.read_point_cloud(str(a.dir / 'measured_points.ply'))
    P = np.asarray(cloud.points); C = np.asarray(cloud.colors)
    poses = np.loadtxt(a.dir / 'poses.txt', ndmin=2).reshape(-1, 3, 4); cams = poses[:, :, 3]
    print(f'{len(P):,} points, {len(cams)} cameras', flush=True)

    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(20))
    N = np.asarray(cloud.normals).copy()
    _, nearest_cam = cKDTree(cams).query(P)
    flip = np.einsum('ij,ij->i', N, cams[nearest_cam] - P) < 0; N[flip] *= -1

    # grid vertices near the points
    base = np.unique(np.floor(P / v).astype(np.int64), axis=0)
    r = np.arange(-a.band, a.band + 1); offs = np.stack(np.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)
    enc = lambda q: ((q[:, 0] + 2 ** 20) << 42) | ((q[:, 1] + 2 ** 20) << 21) | (q[:, 2] + 2 ** 20)
    keys = np.unique(np.concatenate([enc(base + o) for o in offs]))
    cand = np.stack([(keys >> 42) - 2 ** 20, ((keys >> 21) & (2 ** 21 - 1)) - 2 ** 20, (keys & (2 ** 21 - 1)) - 2 ** 20], 1)
    X = cand * v
    tree = cKDTree(P); dist, nb = tree.query(X, k=a.k, workers=-1)
    keep = dist[:, 0] < a.max_gap * v
    X, cand, dist, nb = X[keep], cand[keep], dist[keep], nb[keep]
    w = np.exp(-(dist / v) ** 2)
    sd = np.einsum('ikj,ikj->ik', N[nb], X[:, None, :] - P[nb])
    sdf = (w * sd).sum(1) / w.sum(1)
    print(f'{len(X):,} grid vertices with a value', flush=True)

    # put the values into an Open3D voxel grid and run its marching cubes
    res = 8; blocks = np.unique(np.floor_divide(cand, res), axis=0).astype(np.int32)
    grid = o3d.t.geometry.VoxelBlockGrid(('tsdf', 'weight'), (o3c.float32, o3c.float32), (1, 1), voxel_size=v,
                                         block_resolution=res, block_count=int(len(blocks) * 1.3) + 16, device=o3c.Device('CPU:0'))
    buf, _ = grid.hashmap().activate(o3c.Tensor(blocks))
    coords, flat = grid.voxel_coordinates_and_flattened_indices(buf.to(o3c.int32))
    ids = np.rint(coords.numpy() / v).astype(np.int64)
    ck, ik = enc(cand), enc(ids); srt = np.argsort(ck); pos = np.clip(np.searchsorted(ck[srt], ik), 0, len(ck) - 1)
    order = np.where(ck[srt][pos] == ik, srt[pos], -1)
    tsdf = np.ones(len(ids), np.float32); weight = np.zeros(len(ids), np.float32)
    have = order >= 0
    tsdf[have] = np.clip(sdf[order[have]] / (a.band * v), -1, 1); weight[have] = 1
    flat = flat.numpy()
    grid.attribute('tsdf').reshape((-1,))[o3c.Tensor(flat)] = o3c.Tensor(tsdf)
    grid.attribute('weight').reshape((-1,))[o3c.Tensor(flat)] = o3c.Tensor(weight)
    mesh = grid.extract_triangle_mesh(weight_threshold=.5).to_legacy()

    # remove tiny pieces, colour from nearby points
    tri_cluster, counts, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(tri_cluster)] < a.min_triangles); mesh.remove_unreferenced_vertices()
    V = np.asarray(mesh.vertices); _, cn = tree.query(V, k=6, workers=-1)
    mesh.vertex_colors = o3d.utility.Vector3dVector(C[cn].mean(1)); mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(a.output / 'points_mc_mesh.ply'), mesh)
    stats = dict(source=str(a.dir / 'measured_points.ply'), voxel_m=v, k=a.k, band_voxels=a.band, max_gap_voxels=a.max_gap,
                 vertices=len(mesh.vertices), triangles=len(mesh.triangles), surface_area_m2=float(mesh.get_surface_area()),
                 note='Marching cubes on a signed distance computed from measured points only; gaps wider than max_gap stay open.')
    (a.output / 'points_mc_summary.json').write_text(json.dumps(stats, indent=2) + '\n'); print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
