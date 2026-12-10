"""SLAMV3: stereo SLAM for the capstone camera rig, organised as a library with a PySide6 front end.

    slamv3.data         recordings on disk -> StereoRecording in memory
    slamv3.calibration  stereo calibration model, rectification, checkerboard detection and calibration solvers
    slamv3.slam         features, odometry, loop closure, pose graph, dense cloud, the pipeline and its saved output
    slamv3.viewer       point-cloud files, the OpenGL view and a standalone viewer
    slamv3.gui          the desktop application
"""
__version__ = '3.0.0'
