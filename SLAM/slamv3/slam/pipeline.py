"""The stereo SLAM pipeline as one in-process call, reporting what it does through events.

    pipeline = SlamPipeline(recording, calibration, config, on_event=print)
    result = pipeline.run()          # writes <recording>/slamOutput/<time>/ and returns the run

Stages (see STAGES): rectification check -> visual odometry -> loop closure -> dense point cloud -> save.
Events are (kind, data) pairs, sent from the thread that runs the pipeline:
  'stage'     {stage, status: running|done|skipped|failed, summary, seconds}
  'progress'  {stage, fraction, text, overall}
  'frame'     {result: FrameResult}                        every odometry frame
  'loop'      {a, b}                                       a verified loop (frame numbers)
  'optimized' {before: {frame: xyz}, poses: {frame: T}}    keyframe positions before and after loop closure
  'dense'     {frame, depth, points}                       every dense frame (points: kept world points)
  'log'       {text}
Cancel from any thread with `pipeline.cancel()`; the run then stops with data.Cancelled and nothing is saved.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..calibration import Rectifier, StereoCalibration, row_check
from ..config import PipelineConfig
from ..data import Cancelled, StereoRecording
from .dense import build_cloud
from .geometry import path_length
from .loop_closure import close_loops
from .odometry import VisualOdometry
from .output import SlamRun, Trajectory, new_run_dir

STAGES = [
    ('rectify', 'Rectification check', 'Rectified left/right rows must line up (median error <= 1.2 px), or depth is wrong.'),
    ('odometry', 'Visual odometry', 'Corners with stereo depth are tracked into the next frame; PnP gives each frame a pose.'),
    ('loops', 'Loop closure', 'Revisited places are recognised and verified both ways; a pose graph removes the drift.'),
    ('dense', 'Dense point cloud', 'Stereo depth for every posed frame; points that nearby frames agree on are kept.'),
    ('save', 'Save', 'Trajectory, point cloud and settings are written to <recording>/slamOutput/.'),
]
WEIGHTS = dict(rectify=3, odometry=35, loops=30, dense=30, save=2)


@dataclass
class SlamResult:
    run: SlamRun
    trajectory: Trajectory
    stats: dict


class SlamPipeline:
    def __init__(self, recording: StereoRecording, calibration: StereoCalibration, config: PipelineConfig | None = None,
                 on_event: Callable[[str, dict], None] | None = None, check_rows: bool = True, save: bool = True):
        self.rec, self.cal = recording, calibration
        self.cfg = config or PipelineConfig()
        self.emit = on_event or (lambda kind, data: None)
        self.check_rows, self.save_output = check_rows, save
        self._cancel = threading.Event()
        problems = calibration.check()
        if problems:
            raise ValueError('calibration not usable: ' + '; '.join(problems))
        if tuple(calibration.image_size) != recording.image_size:
            raise ValueError(f'calibration is for {calibration.image_size} images, recording has {recording.image_size}')

    def cancel(self):
        self._cancel.set()

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    # ---------- helpers ----------
    def _stages(self) -> list[str]:
        out = ['rectify'] if self.check_rows else []
        out.append('odometry')
        if self.cfg.loop.enabled:
            out.append('loops')
        if self.cfg.dense.enabled:
            out.append('dense')
        if self.save_output:
            out.append('save')
        return out

    def _progress_for(self, stage: str):
        stages = self._stages()
        total = sum(WEIGHTS[s] for s in stages)
        before = sum(WEIGHTS[s] for s in stages[:stages.index(stage)])

        def progress(fraction: float, text: str):
            self.emit('progress', dict(stage=stage, fraction=fraction, text=text,
                                       overall=(before + WEIGHTS[stage] * min(max(fraction, 0), 1)) / total))
        return progress

    def _stage(self, stage: str, status: str, summary: str = '', seconds: float | None = None):
        self.emit('stage', dict(stage=stage, status=status, summary=summary, seconds=seconds))

    # ---------- run ----------
    def run(self) -> SlamResult:
        rec, cfg = self.rec, self.cfg
        rect = Rectifier(self.cal)
        first = max(0, cfg.first_frame)
        last = len(rec) - 1 if cfg.last_frame is None else min(int(cfg.last_frame), len(rec) - 1)
        frames = list(range(first, last + 1))
        if len(frames) < 2:
            raise ValueError('the frame range must contain at least two frames')
        info = dict(recording=str(rec.path), calibration=self.cal.name, frames=len(frames), frame_range=[first, last],
                    config=cfg.to_dict(), started=time.strftime('%Y-%m-%d %H:%M:%S'), stages={}, notes=list(rec.notes))
        stats: dict = {}
        for s in self._stages():
            self._stage(s, 'pending')

        # 1. rectification check
        if self.check_rows:
            t0 = time.time(); self._stage('rectify', 'running')
            sample = frames[::max(1, len(frames) // 15)]
            rows = row_check(self.cal, rec, sample)
            info['stages']['rectify'] = dict(rows, seconds=time.time() - t0)
            summary = f"rows off by {rows['median_abs_dv_px']:.2f} px (median), {rows['within_1p5']:.0%} within 1.5 px"
            if not rows['ok']:
                self._stage('rectify', 'failed', summary + ' - recalibrate, or untick the check to run anyway')
                raise ValueError('rectification check failed: ' + summary)
            self._stage('rectify', 'done', summary, time.time() - t0)

        # 2. visual odometry
        t0 = time.time(); self._stage('odometry', 'running')
        progress = self._progress_for('odometry')
        vo = VisualOdometry(rect, cfg.features, cfg.tracking)
        segments: dict[int, list] = {}
        states: dict[int, str] = {}
        unposed = []
        inliers = []
        for n, i in enumerate(frames):
            if self.cancelled():
                raise Cancelled()
            r = vo.process(i, *rec.pair(i))
            states[i] = r.state
            if r.pose is not None:
                segments.setdefault(r.segment, []).append((i, r.pose))
                inliers.append(r.inliers)
            else:
                unposed.append(i)
            self.emit('frame', dict(result=r))
            if n % 10 == 0 or n == len(frames) - 1:
                posed = len(frames) - len(unposed) - (len(frames) - n - 1)
                progress((n + 1) / len(frames), f'frame {n + 1}/{len(frames)} · {posed} posed · {len(segments)} segment(s)')
        posed = sum(len(s) for s in segments.values())
        if not segments:
            self._stage('odometry', 'failed', 'no frame could be posed')
            raise ValueError('visual odometry posed no frames: check the features and the calibration')
        vo_stats = dict(posed_frames=posed, unposed_frames=len(unposed), segments=len(segments),
                        segment_sizes=sorted((len(s) for s in segments.values()), reverse=True)[:8],
                        median_inliers=float(np.median(inliers)) if inliers else 0,
                        states={k: sum(1 for s in states.values() if s == k) for k in sorted(set(states.values()))})
        info['stages']['odometry'] = dict(vo_stats, seconds=time.time() - t0)
        self._stage('odometry', 'done', f"{posed}/{len(frames)} frames posed in {len(segments)} segment(s), "
                                        f"median {vo_stats['median_inliers']:.0f} inliers", time.time() - t0)

        # 3. loop closure
        relocalized: set[int] = set()
        if cfg.loop.enabled:
            t0 = time.time(); self._stage('loops', 'running')
            lr = close_loops(segments, unposed, rec, rect, cfg.loop, self._progress_for('loops'), self.cancelled,
                             lambda kind, data: self.emit(kind, data))
            poses, pieces = lr.poses, lr.component
            self.emit('optimized', dict(before=lr.keyframe_positions_before, poses=poses, pieces=pieces))
            info['stages']['loops'] = dict(lr.stats, seconds=time.time() - t0)
            loops = lr.loops
            relocalized = set(lr.relocalized)
            e = lr.stats['loop_error_after']
            self._stage('loops', 'done', f"{len(loops)} loops ({lr.stats['loops_kept']} kept), {len(lr.relocalized)} frames relocalised, "
                                         f"largest map {lr.stats['map_pieces'][0]} frames" +
                        (f", loop error {100 * e['trans_m']:.1f} cm after" if e['trans_m'] is not None else ''), time.time() - t0)
        else:
            biggest = sorted(segments, key=lambda s: -len(segments[s]))
            order = {s: n for n, s in enumerate(biggest)}
            poses = {f: T for s in segments for f, T in segments[s]}
            pieces = {f: order[s] for s in segments for f, _ in segments[s]}
            loops = []
        frames_posed = sorted(poses)
        times = rec.times_s()
        trajectory = Trajectory(np.array(frames_posed, int), times[frames_posed], np.array([pieces[f] for f in frames_posed], int),
                                ['relocalized' if f in relocalized else states[f] for f in frames_posed],
                                np.array([poses[f] for f in frames_posed]))
        main = trajectory.piece(0)
        stats.update(posed_frames=len(trajectory), map_piece_0_frames=len(main), loops=len(loops),
                     path_length_m=path_length(main.centres))

        # 4. dense cloud
        cloud = None
        if cfg.dense.enabled:
            t0 = time.time(); self._stage('dense', 'running')
            pose_map = {int(f): T for f, T in zip(main.frames, main.poses)}
            xyz, grey, dstats = build_cloud(rec, rect, list(pose_map), pose_map, cfg.dense, self._progress_for('dense'), self.cancelled,
                                            lambda f, depth, pts: self.emit('dense', dict(frame=f, depth=depth, points=pts)))
            cloud = (xyz, grey)
            info['stages']['dense'] = dict(dstats, seconds=time.time() - t0)
            stats['cloud_points'] = dstats['points']
            self._stage('dense', 'done', f"{dstats['points']:,} points from {dstats['frames']} frames", time.time() - t0)

        info['stats'] = stats
        info['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        run = None
        if self.save_output:
            t0 = time.time(); self._stage('save', 'running')
            run = SlamRun.save(new_run_dir(rec.output_dir), info, self.cal, trajectory, loops, cloud)
            self._stage('save', 'done', str(run.path), time.time() - t0)
        return SlamResult(run, trajectory, stats)

