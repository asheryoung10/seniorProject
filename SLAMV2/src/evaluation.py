"""Evaluate in the first requested camera frame; no scale fitting or alignment."""

import numpy as np


def rotation_error_deg(estimated, expected):
    cosine = (np.trace(estimated[:3, :3].T @ expected[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def relative_ground_truth(poses, start, count):
    return np.linalg.inv(poses[start]) @ poses[start:start + count]


def trajectory_metrics(estimated, expected):
    errors = np.linalg.norm(estimated[:, :3, 3] - expected[:, :3, 3], axis=1)
    distance = np.linalg.norm(np.diff(expected[:, :3, 3], axis=0), axis=1).sum()
    return {
        'position_rmse_m': float(np.sqrt(np.mean(errors ** 2))),
        'endpoint_position_error_m': float(errors[-1]),
        'ground_truth_distance_m': float(distance),
        'evaluation': 'first-frame coordinates; no scale fitting or trajectory alignment',
    }


def save_trajectory_plot(estimated, expected, path, status):
    # Agg avoids macOS GUI requirements while generating a static chart.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    if expected is not None:
        axis.plot(expected[:, 0, 3], expected[:, 2, 3], color='black', label='KITTI ground truth')
    axis.plot(estimated[:, 0, 3], estimated[:, 2, 3], color='tab:red', label='Stereo VO estimate')
    axis.scatter(*estimated[0, [0, 2], 3], color='tab:green', label='Start', zorder=4)
    axis.set(xlabel='X (m)', ylabel='Z (m)', title=f'Stereo VO: {len(estimated)} frames ({status})')
    axis.set_aspect('equal', adjustable='datalim')
    axis.grid(alpha=0.3)
    axis.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def kitti_relative_errors(estimated, expected, step=10, lengths=(100, 200, 300, 400, 500, 600, 700, 800)):
    """KITTI odometry benchmark drift (same definition as the devkit's evaluate_odometry).

    For every `step`-th start frame and each segment length L (m, along the ground-truth
    path), compare the estimated and true relative pose from the start to the first frame
    L metres later. Returns mean translation error in percent and rotation error in deg per
    100 m, plus the number of segments. Independent of where along the path drift happens,
    unlike first-frame RMSE.
    """
    estimated, expected = np.asarray(estimated), np.asarray(expected)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(expected[:, :3, 3], axis=0), axis=1))]
    translation, rotation = [], []
    for first in range(0, len(expected), step):
        for length in lengths:
            later = np.flatnonzero(distance > distance[first] + length)
            if not len(later):
                continue
            last = later[0]
            true_delta = np.linalg.inv(expected[first]) @ expected[last]
            estimated_delta = np.linalg.inv(estimated[first]) @ estimated[last]
            error = np.linalg.inv(estimated_delta) @ true_delta
            translation.append(np.linalg.norm(error[:3, 3]) / length)
            rotation.append(np.radians(rotation_error_deg(error, np.eye(4))) / length)
    if not translation:
        return dict(translation_error_percent=None, rotation_error_deg_per_100m=None, segments=0)
    return dict(translation_error_percent=float(100 * np.mean(translation)),
                rotation_error_deg_per_100m=float(np.degrees(np.mean(rotation)) * 100), segments=len(translation))
