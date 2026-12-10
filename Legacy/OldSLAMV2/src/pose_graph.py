"""SE(3) pose graph: keyframe poses T_world_camera and relative-pose edges.

Edge (i, j, Z) measures Z = inverse(T_i) @ T_j, i.e. camera j expressed in camera i.
Residual: E = inverse(Z) @ inverse(T_i) @ T_j, r = [rotation_vector(E) / sigma_rot,
translation(E) / sigma_trans]. Updates are applied on the right: T <- T @ exp(delta).
Stereo VO is metric, so this is SE(3) (no scale), unlike monocular Sim(3).

Each connected component keeps its own gauge: its first node is held fixed.
Components that no edge joins are never forced into one coordinate frame.
"""

import cv2
import numpy as np


def exp_se3(delta):
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(np.asarray(delta[:3], float))[0]
    transform[:3, 3] = delta[3:]
    return transform


def relative(a, b):
    return np.linalg.inv(a) @ b


def edge_error(t_i, t_j, measurement):
    error = np.linalg.inv(measurement) @ relative(t_i, t_j)
    return np.r_[cv2.Rodrigues(error[:3, :3])[0].ravel(), error[:3, 3]]


class PoseGraph:
    def __init__(self):
        self.poses, self.edges = {}, []

    def add_node(self, key, pose):
        self.poses[key] = np.asarray(pose, float).copy()

    def add_edge(self, i, j, measurement, sigma_rot_rad, sigma_trans_m, kind='odometry', robust=False):
        if i not in self.poses or j not in self.poses or i == j:
            raise ValueError('Edge needs two different existing nodes')
        self.edges.append(dict(i=i, j=j, z=np.asarray(measurement, float).copy(), kind=kind, robust=robust,
                               scale=np.r_[[1 / sigma_rot_rad] * 3, [1 / sigma_trans_m] * 3]))

    def components(self):
        parent = {key: key for key in self.poses}

        def root(key):
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        for edge in self.edges:
            parent[root(edge['i'])] = root(edge['j'])
        groups = {}
        for key in sorted(self.poses):
            groups.setdefault(root(key), []).append(key)
        return sorted(groups.values(), key=lambda members: members[0])

    def chain_initialize(self, anchors):
        """Re-express each component in its anchor's frame by walking edges (breadth first).

        Needed when an edge joins nodes whose poses come from different, unconnected VO
        segments: their stored poses live in different origins. Nodes keep their pose
        if they are already in the anchor's segment (`anchors[key]` decides membership).
        """
        for members in self.components():
            anchor = members[0]
            frame = anchors[anchor]
            placed = {key for key in members if anchors[key] == frame}
            frontier = list(placed)
            adjacency = {}
            for edge in self.edges:
                adjacency.setdefault(edge['i'], []).append((edge['j'], edge['z']))
                adjacency.setdefault(edge['j'], []).append((edge['i'], np.linalg.inv(edge['z'])))
            while frontier:
                key = frontier.pop(0)
                for neighbour, measurement in adjacency.get(key, []):
                    if neighbour in placed:
                        continue
                    # Move the neighbour's whole segment rigidly with this one edge.
                    offset = self.poses[key] @ measurement @ np.linalg.inv(self.poses[neighbour])
                    segment = [k for k in members if anchors[k] == anchors[neighbour] and k not in placed]
                    for other in segment:
                        self.poses[other] = offset @ self.poses[other]
                        placed.add(other)
                        frontier.append(other)

    def residuals(self, poses=None):
        poses = self.poses if poses is None else poses
        return [edge['scale'] * edge_error(poses[edge['i']], poses[edge['j']], edge['z']) for edge in self.edges]

    def cost(self, poses=None, huber=1.0):
        total = 0.
        for edge, r in zip(self.edges, self.residuals(poses)):
            norm = np.linalg.norm(r)
            total += norm ** 2 if not edge['robust'] or norm <= huber else 2 * huber * norm - huber ** 2
        return total

    def optimize(self, iterations=50, huber=1.0):
        """Levenberg-Marquardt with numeric 6x12 edge Jacobians; first node per component fixed."""
        fixed = {members[0] for members in self.components()}
        free = [key for key in sorted(self.poses) if key not in fixed]
        column = {key: 6 * n for n, key in enumerate(free)}
        damping, history = 1e-3, [self.cost(huber=huber)]
        for _ in range(iterations):
            size = 6 * len(free)
            hessian, gradient = np.zeros((size, size)), np.zeros(size)
            for edge in self.edges:
                i, j = edge['i'], edge['j']
                r = edge['scale'] * edge_error(self.poses[i], self.poses[j], edge['z'])
                norm = np.linalg.norm(r)
                weight = 1. if not edge['robust'] or norm <= huber else huber / norm
                blocks = {}
                for key in [i, j]:
                    if key in fixed:
                        continue
                    jacobian = np.empty((6, 6))
                    for k in range(6):
                        step = np.zeros(6)
                        step[k] = 1e-6
                        # Only the edge's two poses matter; perturb the one being differentiated.
                        perturbed = self.poses[key] @ exp_se3(step)
                        t_i, t_j = (perturbed, self.poses[j]) if key == i else (self.poses[i], perturbed)
                        jacobian[:, k] = (edge['scale'] * edge_error(t_i, t_j, edge['z']) - r) / 1e-6
                    blocks[key] = jacobian
                for a, ja in blocks.items():
                    ca = column[a]
                    gradient[ca:ca + 6] += weight * ja.T @ r
                    for b, jb in blocks.items():
                        cb = column[b]
                        hessian[ca:ca + 6, cb:cb + 6] += weight * ja.T @ jb
            if not free:
                break
            while True:
                step = -np.linalg.solve(hessian + damping * np.diag(np.diag(hessian) + 1e-9), gradient)
                trial = dict(self.poses)
                for key in free:
                    trial[key] = self.poses[key] @ exp_se3(step[column[key]:column[key] + 6])
                trial_cost = self.cost(trial, huber)
                if trial_cost < history[-1]:
                    self.poses, damping = trial, max(damping / 3, 1e-9)
                    history.append(trial_cost)
                    break
                damping *= 4
                if damping > 1e8:
                    return history
            if history[-2] - history[-1] < 1e-9 * max(history[-2], 1):
                break
        return history
