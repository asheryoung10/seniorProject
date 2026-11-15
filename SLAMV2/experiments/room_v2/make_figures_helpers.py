"""Shared render helper."""
import numpy as np


def oblique(view, poses, up, size=(760, 560)):
    """Perspective view from above the open side of the scan, looking at the middle of the reconstructed surface."""
    up = up / np.linalg.norm(up); centres = np.array([p[:3, 3] for p in poses.values()])
    target = np.median(view.vertices, axis=0); away = centres.mean(0) - target; away -= (away @ up) * up; away /= np.linalg.norm(away)
    span = float(np.linalg.norm(np.ptp(np.percentile(view.vertices, [5, 95], axis=0), axis=0)))
    eye = target + .85 * span * away + .65 * span * up
    z = target - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    pose = np.eye(4); pose[:3, :3] = np.c_[x, y, z]; pose[:3, 3] = eye
    k = np.array([[.9 * size[0], 0, size[0] / 2], [0, .9 * size[0], size[1] / 2], [0, 0, 1]])
    return view.render(k, pose, size)[0]
