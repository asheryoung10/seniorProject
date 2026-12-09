"""Stereo SLAM: features -> odometry -> loop closure -> dense cloud, run by `SlamPipeline`."""
from .output import SlamRun, Trajectory, list_runs
from .pipeline import STAGES, SlamPipeline, SlamResult

__all__ = ['SlamRun', 'Trajectory', 'list_runs', 'STAGES', 'SlamPipeline', 'SlamResult']
