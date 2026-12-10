"""Editors generated from the parameter dataclasses in `slamv3.config`.

`SPECS` gives each field a label, a range and a tooltip; `ParamForm` builds spin boxes / check boxes from it, edits a
copy of the dataclass and emits `changed` with the new value.
"""
from __future__ import annotations

from dataclasses import fields, replace

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QFormLayout, QSpinBox, QWidget

# field -> (label, minimum, maximum, step, decimals, tooltip). decimals None = integer.
SPECS: dict[str, tuple] = {
    # FeatureParams
    'clahe_clip': ('CLAHE clip', 0, 10, .5, 1, 'Local contrast equalisation before detection (0 = off). Makes dark scenes '
                                              'trackable, but also amplifies sensor noise on plain surfaces.'),
    'blur_sigma': ('Blur sigma', 0, 5, .25, 2, 'Gaussian blur before detection (0 = off). Suppresses pixel noise.'),
    'max_corners': ('Max corners', 50, 10000, 100, None, 'Upper limit on corners per image.'),
    'quality_level': ('Quality level', .0001, .5, .001, 4, 'Shi-Tomasi threshold RELATIVE to the strongest corner in the '
                                                         'image. On a frame of plain wall the strongest corner is noise, '
                                                         'so this alone does not stop noise corners.'),
    'min_distance': ('Min distance px', 1, 100, 1, None, 'Minimum spacing between corners.'),
    'block_size': ('Block size', 3, 15, 2, None, 'Neighbourhood used for the corner score.'),
    'min_eigenvalue': ('Min corner strength', 0, .05, .0001, 5, 'ABSOLUTE floor on the corner score (cornerMinEigenVal of '
                                                              'the processed image). 0 = off. Corners below it are drawn red.'),
    'min_local_contrast': ('Min local contrast', 0, 60, .5, 1, 'Grey-level standard deviation around the corner in the RAW '
                                                             'image (before CLAHE). Low on untextured surfaces however '
                                                             'much CLAHE stretches them. 0 = off. Rejected corners are magenta.'),
    'contrast_window': ('Contrast window px', 3, 61, 2, None, 'Side of the window used for local contrast.'),
    'grid_cols': ('Grid columns', 0, 16, 1, None, 'Spread corners over a grid of cells (0 = off).'),
    'grid_rows': ('Grid rows', 0, 16, 1, None, 'Rows of that grid (0 = off).'),
    'stereo_max_row_diff_px': ('Stereo row tolerance px', .1, 10, .1, 2, 'A corner found in the right image must lie '
                                                                         'on the same rectified row within this.'),
    'track_backtrack_px': ('Track back-check px', .05, 5, .05, 2, 'Forward-backward optical flow must return within this.'),
    # TrackingParams
    'min_depth_m': ('Min depth m', .05, 5, .05, 2, 'Nearer stereo points are not used.'),
    'max_depth_m': ('Max depth m', .5, 50, .5, 1, 'Farther stereo points are not used (depth error grows with distance squared).'),
    'max_reprojection_px': ('Stereo reprojection px', .1, 10, .1, 2, 'Triangulated points must reproject within this in both images.'),
    'min_inliers': ('Min PnP inliers', 8, 500, 1, None, 'A frame needs this many inliers to get a pose.'),
    'min_inlier_ratio': ('Min inlier ratio', 0, 1, .05, 2, 'Fraction of tracked points that must be inliers.'),
    'pnp_reprojection_px': ('PnP reprojection px', .5, 10, .1, 2, 'RANSAC inlier threshold for the pose.'),
    'reference_frames': ('Reference keyframes', 1, 10, 1, None, 'Recent keyframes tried before a frame counts as lost.'),
    'max_gap': ('Max gap frames', 1, 300, 1, None, 'Frames without a pose before a new, unconnected segment starts.'),
    'min_init_points': ('Points to start', 8, 1000, 1, None, 'Stereo points needed to start a segment.'),
    'use_local_map': ('Local map fallback', None, None, None, None, 'Track against recent map points when keyframe tracking fails.'),
    # LoopParams
    'enabled': ('Enabled', None, None, None, None, 'Run this stage.'),
    'keyframe_step': ('Keyframe every n frames', 1, 50, 1, None, 'Every n-th posed frame is a pose-graph node.'),
    'min_separation_s': ('Min loop separation s', 0, 600, 1, 1, 'Loops only between frames at least this far apart in time.'),
    'shortlist': ('Candidates per keyframe', 1, 50, 1, None, 'Most similar earlier keyframes checked for a loop.'),
    'min_similarity': ('Min similarity', 0, 1, .05, 2, 'Thumbnail similarity a candidate needs.'),
    'relocalize': ('Relocalise lost frames', None, None, None, None, 'Try to place frames odometry left without a pose.'),
    'odometry_sigma_rot_rad': ('Odometry sigma rot rad', .0001, 1, .001, 4, 'Uncertainty of an odometry edge (rotation).'),
    'odometry_sigma_trans_m': ('Odometry sigma trans m', .0001, 1, .005, 4, 'Uncertainty of an odometry edge (translation).'),
    'loop_sigma_rot_rad': ('Loop sigma rot rad', .0001, 1, .005, 4, 'Uncertainty of a loop edge (rotation).'),
    'loop_sigma_trans_m': ('Loop sigma trans m', .0001, 1, .005, 4, 'Uncertainty of a loop edge (translation).'),
    # DenseParams
    'frame_step': ('Use every n-th frame', 1, 50, 1, None, 'Depth maps from every n-th posed frame.'),
    'voxel_m': ('Voxel m', .002, .2, .002, 3, 'Points are averaged in cubes of this size.'),
    'neighbours': ('Neighbour frames', 0, 10, 1, None, 'Posed frames on each side that are checked for agreement.'),
    'max_id_gap': ('Max neighbour gap', 1, 100, 1, None, 'Neighbours must be within this many recording frames.'),
    'min_agree': ('Min agreeing frames', 0, 10, 1, None, 'A depth pixel is kept when this many neighbours agree.'),
    'tol_px': ('Agreement tolerance px', .1, 10, .1, 2, 'Allowed disparity difference when neighbours are compared.'),
    'num_disparities': ('Disparities', 16, 512, 16, None, 'SGBM search range (multiple of 16).'),
    'uniqueness': ('Uniqueness', 0, 50, 1, None, 'SGBM uniqueness ratio.'),
    'scale': ('Matching scale', .25, 1, .25, 2, 'Images are matched at this scale (0.5 = half resolution).'),
    'lr_check_px': ('Left-right check px', 0, 10, .5, 1, 'Left and right disparities must agree within this.'),
    'edge_relative': ('Depth edge limit', 0, 1, .01, 2, 'Depth pixels at depth jumps larger than this fraction are removed.'),
}

# fields of DenseParams that share a name with FeatureParams/TrackingParams but mean something else
DENSE_OVERRIDES = {
    'block_size': ('SGBM block size', 3, 21, 2, None, 'SGBM matching window.'),
    'blur_sigma': ('Blur sigma', 0, 5, .25, 2, 'Gaussian blur before stereo matching.'),
    'clahe_clip': ('CLAHE clip', 0, 10, .5, 1, 'Contrast equalisation before stereo matching (0 = off).'),
    'min_depth_m': ('Min depth m', .05, 5, .05, 2, 'Nearer depth pixels are dropped.'),
    'max_depth_m': ('Max depth m', .5, 50, .5, 1, 'Farther depth pixels are dropped.'),
}
LOOP_OVERRIDES = {'min_inliers': ('Min loop inliers', 8, 500, 1, None, 'PnP inliers needed in both directions to accept a loop.')}


class ParamForm(QWidget):
    """Edits one parameter dataclass. `names` limits and orders the fields shown."""
    changed = Signal(object)

    def __init__(self, value, names: list[str] | None = None, overrides: dict | None = None, parent=None):
        super().__init__(parent)
        self.value = value
        self.overrides = overrides or {}
        self.editors: dict[str, QWidget] = {}
        form = QFormLayout(self)
        form.setContentsMargins(4, 4, 4, 4)
        form.setVerticalSpacing(4)
        all_names = [f.name for f in fields(value)]
        for name in names or all_names:
            spec = self.overrides.get(name) or SPECS.get(name)
            if spec is None:
                continue
            label, lo, hi, step, decimals, tip = spec
            current = getattr(value, name)
            if isinstance(current, bool):
                editor = QCheckBox()
                editor.toggled.connect(lambda on, n=name: self._set(n, bool(on)))
            elif decimals is None:
                editor = QSpinBox()
                editor.setRange(int(lo), int(hi)); editor.setSingleStep(int(step))
                editor.valueChanged.connect(lambda v, n=name: self._set(n, int(v)))
            else:
                editor = QDoubleSpinBox()
                editor.setDecimals(decimals); editor.setRange(lo, hi); editor.setSingleStep(step)
                editor.valueChanged.connect(lambda v, n=name: self._set(n, float(v)))
            editor.setToolTip(tip)
            if not isinstance(editor, QCheckBox):
                editor.setKeyboardTracking(False)
            self.editors[name] = editor
            form.addRow(label, editor)
            form.labelForField(editor).setToolTip(tip)
        self.set_value(value)

    def set_value(self, value):
        self.value = value
        for name, editor in self.editors.items():
            editor.blockSignals(True)
            v = getattr(value, name)
            editor.setChecked(v) if isinstance(editor, QCheckBox) else editor.setValue(v)
            editor.blockSignals(False)

    def _set(self, name: str, v):
        self.value = replace(self.value, **{name: v})
        self.changed.emit(self.value)
