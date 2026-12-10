"""All tunable parameters of the pipeline, grouped by stage.

Every group is a plain dataclass so it can be edited in the GUI, saved next to a SLAM run (run.json) and loaded again.
Defaults reproduce the SLAM.v2 room pipeline (KLT front end with recovery, loop closure, dense agreement cloud), with
the new feature filters switched off.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields


@dataclass
class FeatureParams:
    """Shi-Tomasi corners for tracking, plus filters against corners on untextured surfaces.

    Shi-Tomasi's quality level is *relative* to the strongest corner in the image. In a frame that only shows a plain
    wall the strongest "corner" is image noise amplified by CLAHE, so noise passes. The two absolute filters stop that:
    `min_eigenvalue` (corner strength on the processed image) and `min_local_contrast` (grey-level standard deviation
    around the corner on the *raw* image, before CLAHE, which is low on a plain wall however strongly CLAHE stretches it).
    """
    clahe_clip: float = 2.0          # contrast equalisation before detection (0 = off)
    blur_sigma: float = 0.0          # Gaussian blur before detection (0 = off); suppresses sensor noise
    max_corners: int = 1500
    quality_level: float = 0.005     # relative to the strongest corner in the image
    min_distance: int = 7            # px between corners
    block_size: int = 3
    min_eigenvalue: float = 0.0      # absolute corner strength floor (0 = off); typical useful range 1e-4 .. 5e-3
    min_local_contrast: float = 0.0  # raw grey-level std in a window around the corner (0 = off); try 4-8
    contrast_window: int = 15        # px, side of that window
    grid_cols: int = 0               # spread corners over a grid (0 = off) ...
    grid_rows: int = 0               # ... at most max_corners / (cols*rows) per cell
    stereo_max_row_diff_px: float = 1.5
    track_backtrack_px: float = 0.5  # forward-backward LK check


@dataclass
class TrackingParams:
    min_depth_m: float = 0.15
    max_depth_m: float = 6.0         # sparse stereo points farther than this are not used for tracking
    max_reprojection_px: float = 1.5  # stereo triangulation check
    min_inliers: int = 20
    min_inlier_ratio: float = 0.4
    pnp_reprojection_px: float = 2.0
    reference_frames: int = 3        # recent keyframes tried before giving up on a frame
    max_gap: int = 15                # frames without a pose before a new, unconnected segment starts
    min_init_points: int = 40        # stereo points needed to start a segment
    use_local_map: bool = True       # fall back to tracking against recent map points


@dataclass
class LoopParams:
    enabled: bool = True
    keyframe_step: int = 2           # every n-th posed frame of a segment is a pose-graph node
    min_separation_s: float = 8.0    # loops only between keyframes at least this far apart in time
    shortlist: int = 8
    min_similarity: float = 0.5
    min_inliers: int = 30
    relocalize: bool = True          # try to place frames odometry left without a pose
    odometry_sigma_rot_rad: float = 0.005
    odometry_sigma_trans_m: float = 0.02
    loop_sigma_rot_rad: float = 0.02
    loop_sigma_trans_m: float = 0.05


@dataclass
class DenseParams:
    enabled: bool = True
    frame_step: int = 1
    voxel_m: float = 0.01
    neighbours: int = 3              # posed frames on each side checked for agreement
    max_id_gap: int = 12             # neighbours must be within this many recording frames
    min_agree: int = 2
    tol_px: float = 1.5              # allowed disparity error
    min_depth_m: float = 0.3
    max_depth_m: float = 4.5
    # SGBM matcher ("E" in SLAM.v2): half resolution, slight blur, HH mode
    num_disparities: int = 112
    block_size: int = 7
    uniqueness: int = 5
    scale: float = 0.5
    blur_sigma: float = 1.0
    clahe_clip: float = 2.0
    lr_check_px: float = 1.5
    edge_relative: float = 0.05


@dataclass
class PipelineConfig:
    features: FeatureParams = field(default_factory=FeatureParams)
    tracking: TrackingParams = field(default_factory=TrackingParams)
    loop: LoopParams = field(default_factory=LoopParams)
    dense: DenseParams = field(default_factory=DenseParams)
    first_frame: int = 0
    last_frame: int | None = None    # inclusive; None = to the end

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'PipelineConfig':
        def build(kind, values):
            names = {f.name for f in fields(kind)}
            return kind(**{k: v for k, v in (values or {}).items() if k in names})
        return cls(features=build(FeatureParams, d.get('features')), tracking=build(TrackingParams, d.get('tracking')),
                   loop=build(LoopParams, d.get('loop')), dense=build(DenseParams, d.get('dense')),
                   first_frame=int(d.get('first_frame', 0)), last_frame=d.get('last_frame'))
