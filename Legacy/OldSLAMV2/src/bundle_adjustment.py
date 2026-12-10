"""Windowed stereo bundle adjustment (NumPy only): camera poses and 3D points together.

Minimises robust (Huber) reprojection error over a window of cameras. Each observation is
the left-image pixel (u, v) and, when the point was matched in the right image too, the
right-image column u_r. In a rectified pair u_r = u - f*b / z, so a stereo observation also
constrains depth (the same idea as ORB-SLAM's stereo keypoints). An optional fourth column
is the observation's pixel standard deviation (ORB-SLAM uses 1.2^octave: features found on
coarser pyramid levels are less precise); residuals are divided by it before the Huber loss.

Cameras are T_cw (world -> camera) with left updates T <- exp(delta) T, delta = (omega, nu):
x_c' = x_c + omega x x_c + nu, so dx_c/d(omega, nu) = [-[x_c]_x | I] and dx_c/dX = R.
Normal equations are solved with the Schur complement: points are 3x3 blocks, inverted
in batch and eliminated, leaving a small 6C x 6C system for the cameras. Levenberg-Marquardt
damping scales the diagonal; a step is kept only if the robust cost drops. Cameras marked
fixed hold the gauge (stereo is metric, so one fixed camera suffices).
"""

import cv2
import numpy as np


def _skew(v):
    out = np.zeros((len(v), 3, 3))
    out[:, 0, 1], out[:, 0, 2], out[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    out[:, 1, 0], out[:, 2, 0], out[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    return out


def _exp(delta):
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(np.asarray(delta[:3], float))[0]
    transform[:3, 3] = delta[3:]
    return transform


class StereoProblem:
    """Fixed observation structure; poses and points change during optimisation."""

    def __init__(self, cam_idx, pt_idx, observations, intrinsic, focal_baseline, huber_px=2.0):
        self.cam, self.pt = np.asarray(cam_idx, int), np.asarray(pt_idx, int)
        observations = np.asarray(observations, float)
        observations = observations.reshape(len(observations), -1) if observations.size else np.empty((0, 3))
        self.obs = observations[:, :3]
        self.sigma = observations[:, 3] if observations.shape[1] > 3 else np.ones(len(observations))
        self.stereo = np.isfinite(self.obs[:, 2])
        self.fx, self.fy = intrinsic[0, 0], intrinsic[1, 1]
        self.cx, self.cy = intrinsic[0, 2], intrinsic[1, 2]
        self.fb, self.huber = float(focal_baseline), float(huber_px)

    def residuals(self, poses, points):
        camera = (np.einsum('oij,oj->oi', poses[self.cam, :3, :3], points[self.pt]) + poses[self.cam, :3, 3])
        z = camera[:, 2]
        safe = np.where(z > 1e-6, z, 1e-6)
        u = self.fx * camera[:, 0] / safe + self.cx
        v = self.fy * camera[:, 1] / safe + self.cy
        error = np.stack([u - self.obs[:, 0], v - self.obs[:, 1],
                          np.where(self.stereo, u - self.fb / safe - self.obs[:, 2], 0.)], axis=1)
        return error / self.sigma[:, None], camera, z > 1e-6

    def robust_cost(self, error, valid):
        norm = np.linalg.norm(error, axis=1)
        cost = np.where(norm <= self.huber, norm ** 2, 2 * self.huber * norm - self.huber ** 2)
        return float(np.sum(np.where(valid, cost, 2 * self.huber * 1e3)))

    def normal_equations(self, poses, points):
        error, camera, valid = self.residuals(poses, points)
        x, y, z = camera[:, 0], camera[:, 1], np.where(valid, camera[:, 2], 1.)
        projection = np.zeros((len(z), 3, 3))
        projection[:, 0, 0], projection[:, 0, 2] = self.fx / z, -self.fx * x / z ** 2
        projection[:, 1, 1], projection[:, 1, 2] = self.fy / z, -self.fy * y / z ** 2
        projection[:, 2] = projection[:, 0]
        projection[:, 2, 2] += self.fb / z ** 2
        projection[~self.stereo, 2] = 0
        projection /= self.sigma[:, None, None]  # whitened, like the residuals
        motion = np.concatenate([-_skew(camera), np.broadcast_to(np.eye(3), (len(z), 3, 3))], axis=2)
        jp = projection @ motion                       # (O, 3, 6)
        jl = projection @ poses[self.cam, :3, :3]      # (O, 3, 3)
        norm = np.linalg.norm(error, axis=1)
        weight = np.where(norm <= self.huber, 1., self.huber / np.maximum(norm, 1e-12)) * valid
        jp_w = jp * weight[:, None, None]
        return (np.einsum('oai,oaj->oij', jp_w, jp), np.einsum('oai,oaj->oij', jp_w, jl),
                np.einsum('oai,oaj->oij', jl * weight[:, None, None], jl),
                np.einsum('oai,oa->oi', jp_w, error), np.einsum('oai,oa->oi', jl * weight[:, None, None], error))

    def step(self, poses, points, fixed, damping):
        """LM step (delta per camera, delta per point) from the Schur-reduced camera system.

        Windows have few cameras, so the camera-point blocks are laid out densely as
        (points, cameras, 6, 3) and the Schur complement is one matrix product.
        """
        a, b, c, g_cam, g_pt = self.normal_equations(poses, points)
        cameras, count = len(poses), len(points)
        h_cc = np.array([a[self.cam == k].sum(axis=0) for k in range(cameras)]).reshape(cameras, 6, 6)
        grad_c = np.array([g_cam[self.cam == k].sum(axis=0) for k in range(cameras)]).reshape(cameras, 6)
        h_pp = np.zeros((count, 3, 3))
        np.add.at(h_pp, self.pt, c)
        grad_p = np.zeros((count, 3))
        np.add.at(grad_p, self.pt, g_pt)
        coupling = np.zeros((count, cameras, 6, 3))
        np.add.at(coupling, (self.pt, self.cam), b)
        diagonal = np.arange(3)
        h_pp[:, diagonal, diagonal] *= 1 + damping
        h_pp[:, diagonal, diagonal] += 1e-9
        h_pp_inv = np.linalg.inv(h_pp)
        e = np.einsum('pcis,pst->pcit', coupling, h_pp_inv)          # B Hpp^-1 per point and camera
        size = 6 * cameras
        schur = -(e.transpose(1, 2, 0, 3).reshape(size, -1) @ coupling.transpose(1, 2, 0, 3).reshape(size, -1).T)
        diagonal6 = np.arange(6)
        damped = h_cc.copy()
        damped[:, diagonal6, diagonal6] = damped[:, diagonal6, diagonal6] * (1 + damping) + 1e-9
        for k in range(cameras):
            schur[6 * k:6 * k + 6, 6 * k:6 * k + 6] += damped[k]
        rhs = (-grad_c + np.einsum('pcis,ps->ci', e, grad_p)).ravel()
        free = np.flatnonzero(~np.asarray(fixed, bool))
        rows = (6 * free[:, None] + diagonal6).ravel()
        delta_cam = np.zeros((cameras, 6))
        if len(free):
            delta_cam[free] = np.linalg.solve(schur[np.ix_(rows, rows)], rhs[rows]).reshape(-1, 6)
        back = np.einsum('pcis,ci->ps', coupling, delta_cam)
        delta_pt = np.einsum('pij,pj->pi', h_pp_inv, -grad_p - back)
        return delta_cam, delta_pt


def bundle_adjust(poses_cw, points, cam_idx, pt_idx, observations, intrinsic, focal_baseline, fixed,
                  iterations=10, huber_px=2.0):
    """Returns (poses_cw, points, per-observation error norm in sigmas (px if no sigma), cost history)."""
    problem = StereoProblem(cam_idx, pt_idx, observations, intrinsic, focal_baseline, huber_px)
    poses, points = np.array(poses_cw, float), np.array(points, float)
    error, _, valid = problem.residuals(poses, points)
    history, damping = [problem.robust_cost(error, valid)], 1e-4
    for _ in range(iterations):
        while True:
            delta_cam, delta_pt = problem.step(poses, points, fixed, damping)
            trial_poses = np.array([_exp(d) @ p for d, p in zip(delta_cam, poses)])
            trial_points = points + delta_pt
            error, _, valid = problem.residuals(trial_poses, trial_points)
            cost = problem.robust_cost(error, valid)
            if cost < history[-1]:
                poses, points, damping = trial_poses, trial_points, max(damping / 3, 1e-9)
                break
            damping *= 6
            if damping > 1e6:
                break
        if damping > 1e6 or history[-1] - cost < 1e-6 * history[-1]:
            history.append(min(cost, history[-1]))
            break
        history.append(cost)
    error, _, valid = problem.residuals(poses, points)
    return poses, points, np.where(valid, np.linalg.norm(error, axis=1), np.inf), history
