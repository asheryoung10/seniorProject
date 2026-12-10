"""SE(3) pose graph: keyframe poses T_world_camera and relative-pose edges.

Edge (i, j, Z) measures Z = inverse(T_i) @ T_j (camera j in camera i). Stereo is metric, so there is no scale.
Each connected component keeps its own gauge; components no edge joins are never forced into one frame.
Optimisation uses Open3D's sparse Levenberg-Marquardt per component. Loop and relocalisation edges are already verified
geometrically before they are added; after optimising, any that still disagree with the solution (more than
`max_rot_deg` / `max_trans_m`) are removed and the component is optimised again from its initial poses.
(Open3D's own line process is not used: it discards a single loop edge that disagrees with a long drifting chain,
which is exactly the edge loop closure needs.)
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

from .geometry import relative

REG = o3d.pipelines.registration


class PoseGraph:
    def __init__(self):
        self.poses: dict[int, np.ndarray] = {}
        self.edges: list[dict] = []

    def add_node(self, key: int, pose: np.ndarray):
        self.poses[key] = np.asarray(pose, float).copy()

    def add_edge(self, i: int, j: int, measurement: np.ndarray, sigma_rot_rad: float, sigma_trans_m: float,
                 kind: str = 'odometry'):
        if i not in self.poses or j not in self.poses or i == j:
            raise ValueError('edge needs two different existing nodes')
        info = np.diag([1 / sigma_rot_rad ** 2] * 3 + [1 / sigma_trans_m ** 2] * 3)
        self.edges.append(dict(i=i, j=j, z=np.asarray(measurement, float).copy(), kind=kind, info=info))

    def components(self) -> list[list[int]]:
        parent = {k: k for k in self.poses}

        def root(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        for e in self.edges:
            parent[root(e['i'])] = root(e['j'])
        groups: dict[int, list[int]] = {}
        for k in sorted(self.poses):
            groups.setdefault(root(k), []).append(k)
        return sorted(groups.values(), key=lambda m: m[0])

    def chain_initialize(self, frame_of: dict[int, int]):
        """Bring every component into its first node's frame by walking edges breadth first. `frame_of[key]` names the
        coordinate frame a node's stored pose is in (its odometry segment); a node keeps its pose if it is already in
        the anchor's frame, otherwise its whole segment is moved rigidly by the first edge that reaches it."""
        adjacency: dict[int, list] = {}
        for e in self.edges:
            adjacency.setdefault(e['i'], []).append((e['j'], e['z']))
            adjacency.setdefault(e['j'], []).append((e['i'], np.linalg.inv(e['z'])))
        for members in self.components():
            frame = frame_of[members[0]]
            placed = {k for k in members if frame_of[k] == frame}
            frontier = list(placed)
            while frontier:
                key = frontier.pop(0)
                for other, z in adjacency.get(key, []):
                    if other in placed:
                        continue
                    offset = self.poses[key] @ z @ np.linalg.inv(self.poses[other])
                    for k in [m for m in members if frame_of[m] == frame_of[other] and m not in placed]:
                        self.poses[k] = offset @ self.poses[k]
                        placed.add(k)
                        frontier.append(k)

    def edge_errors(self, kind: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(rotation deg, translation m) residual of each edge (of one kind) at the current poses."""
        rot, trans = [], []
        for e in self.edges:
            if kind is not None and e['kind'] != kind:
                continue
            d = np.linalg.inv(e['z']) @ relative(self.poses[e['i']], self.poses[e['j']])
            rot.append(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))))
            trans.append(np.linalg.norm(d[:3, 3]))
        return np.asarray(rot), np.asarray(trans)

    def optimize(self, iterations: int = 100, max_rot_deg: float = 5.0, max_trans_m: float = 0.25, rounds: int = 3) -> dict:
        """Optimise each component that has a non-odometry edge. Returns what was done per component."""
        report = []
        for members in self.components():
            member_set = set(members)
            edges = [e for e in self.edges if e['i'] in member_set]
            if not any(e['kind'] != 'odometry' for e in edges):
                continue
            initial = {k: self.poses[k].copy() for k in members}
            removed = []
            for _ in range(rounds):
                for k in members:
                    self.poses[k] = initial[k].copy()
                self._solve(members, edges, iterations)
                bad = []
                for e in edges:
                    if e['kind'] == 'odometry':
                        continue
                    d = np.linalg.inv(e['z']) @ relative(self.poses[e['i']], self.poses[e['j']])
                    rot = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
                    if rot > max_rot_deg or np.linalg.norm(d[:3, 3]) > max_trans_m:
                        bad.append(e)
                if not bad:
                    break
                worst = max(bad, key=lambda e: np.linalg.norm(
                    (np.linalg.inv(e['z']) @ relative(self.poses[e['i']], self.poses[e['j']]))[:3, 3]))
                edges.remove(worst); self.edges.remove(worst); removed.append(worst['kind'])
            report.append(dict(nodes=len(members), edges=len(edges), removed_edges=removed))
        return dict(components_optimized=report)

    def _solve(self, members: list[int], edges: list[dict], iterations: int):
        index = {k: n for n, k in enumerate(members)}
        graph = REG.PoseGraph()
        for k in members:
            graph.nodes.append(REG.PoseGraphNode(self.poses[k]))
        for e in edges:
            # Open3D edge (source, target, T) maps source-camera points into the target camera: T = inv(T_t) @ T_s.
            # Our Z = inv(T_i) @ T_j, so source = j, target = i.
            graph.edges.append(REG.PoseGraphEdge(index[e['j']], index[e['i']], e['z'], e['info'], uncertain=False))
        option = REG.GlobalOptimizationOption(max_correspondence_distance=0.05, edge_prune_threshold=0.25,
                                              preference_loop_closure=1.0, reference_node=0)
        criteria = REG.GlobalOptimizationConvergenceCriteria()
        criteria.max_iteration = iterations
        with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
            REG.global_optimization(graph, REG.GlobalOptimizationLevenbergMarquardt(), criteria, option)
        for k, node in zip(members, graph.nodes):
            self.poses[k] = np.asarray(node.pose).copy()
