"""Pose graph: a drifting odometry loop is pulled back onto the true circle by one loop edge."""
import numpy as np

from slamv3.slam.geometry import exp_se3, relative
from slamv3.slam.pose_graph import PoseGraph


def circle(n=60, radius=3.0):
    poses = []
    for k in range(n):
        a = 2 * np.pi * k / n
        T = exp_se3(np.r_[0, -a, 0, 0, 0, 0])
        T[:3, 3] = [radius * np.sin(a), 0, radius * (1 - np.cos(a))]
        poses.append(T)
    return poses


def test_loop_closure_removes_drift():
    truth = circle()
    drift = exp_se3(np.r_[0, 0.004, 0, 0.01, 0, 0])          # every step slightly wrong
    vo = [truth[0]]
    for a, b in zip(truth, truth[1:]):
        vo.append(vo[-1] @ relative(a, b) @ drift)
    g = PoseGraph()
    for k, p in enumerate(vo):
        g.add_node(k, p)
    for k in range(len(vo) - 1):
        g.add_edge(k, k + 1, relative(vo[k], vo[k + 1]), .005, .02)
    g.add_edge(len(vo) - 1, 0, relative(truth[-1], truth[0]), .002, .005, 'loop')
    end_before = np.linalg.norm(vo[-1][:3, 3] - truth[-1][:3, 3])
    g.optimize()
    end_after = np.linalg.norm(g.poses[len(vo) - 1][:3, 3] - truth[-1][:3, 3])
    assert end_before > .3
    assert end_after < .1 * end_before, (end_before, end_after)
    rot, trans = g.edge_errors('loop')
    assert trans[0] < .05


def test_unconnected_components_untouched():
    g = PoseGraph()
    for k in range(3):
        g.add_node(k, exp_se3(np.r_[0, 0, 0, k, 0, 0]))
    g.add_edge(0, 1, relative(g.poses[0], g.poses[1]), .01, .01)
    before = {k: p.copy() for k, p in g.poses.items()}
    g.optimize()
    assert all(np.allclose(before[k], g.poses[k]) for k in g.poses)
    assert len(g.components()) == 2


def test_wrong_loop_edge_is_removed():
    truth = circle()
    g = PoseGraph()
    for k, p in enumerate(truth):
        g.add_node(k, p)
    for k in range(len(truth) - 1):
        g.add_edge(k, k + 1, relative(truth[k], truth[k + 1]), .005, .02)
    g.add_edge(len(truth) - 1, 0, relative(truth[-1], truth[0]), .02, .05, 'loop')
    g.add_edge(30, 0, exp_se3(np.r_[0, 1.0, 0, 2, 0, 0]), .02, .05, 'loop')     # a false loop
    info = g.optimize()
    assert info['components_optimized'][0]['removed_edges'] == ['loop']
    assert max(np.linalg.norm(g.poses[k][:3, 3] - truth[k][:3, 3]) for k in g.poses) < .05
