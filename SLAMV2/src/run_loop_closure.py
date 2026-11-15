"""Offline loop closure on a recovery VO run (segment_NNN/ folders from run_stereo_export_vo.py).

    python3 src/run_loop_closure.py --data-root "/Users/kyuwonhwang/Downloads/stereo_export 3" \
        --calibration-dir results/stereo_export_3_refined --vo-dir results/stereo_export_3_vo_recovery

Keyframes are every --keyframe-step posed frames of each segment. Odometry edges join
consecutive keyframes of one segment; verified loops (loop_closure.py) may join any two
keyframes, including keyframes of different segments, which then share one frame.
Segments that no loop reaches stay separate components with their own origin.
Writes <vo-dir>/loop_closure/: summary.json, loops.json, optimized_poses.csv, before_after.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from export_session import ExportPlaybackSession
from loop_closure import detect_loops, thumbnail_descriptor
from pose_graph import PoseGraph, edge_error, relative
from relocalization import consistent_links, find_links


def load_segments(vo_dir):
    segments = {}
    for folder in sorted(Path(vo_dir).glob('segment_*')):
        poses = np.loadtxt(folder / 'estimated_poses.txt', ndmin=2).reshape(-1, 3, 4)
        ids = np.loadtxt(folder / 'frame_ids.txt', dtype=int, ndmin=1)
        full = np.tile(np.eye(4), (len(poses), 1, 1))
        full[:, :3] = poses
        segments[int(folder.name.split('_')[1])] = dict(ids=ids.tolist(), poses=full)
    if not segments:
        raise ValueError(f'No segment_NNN folders in {vo_dir}; run run_stereo_export_vo.py --recovery first')
    return segments


def path_length(poses):
    positions = np.asarray(poses)[:, :3, 3]
    return float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))) if len(positions) > 1 else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--calibration-dir', required=True)
    parser.add_argument('--vo-dir', required=True)
    parser.add_argument('--confirm-camera-setup', action='store_true')
    parser.add_argument('--keyframe-step', type=int, default=2)
    parser.add_argument('--min-separation-s', type=float, default=20.0)
    parser.add_argument('--min-inliers', type=int, default=30)
    parser.add_argument('--no-relocalize', action='store_true', help='Skip relocalizing frames VO left unposed')
    parser.add_argument('--reloc-step', type=int, default=1, help='Try every N-th unposed frame')
    args = parser.parse_args()
    session = ExportPlaybackSession(args.data_root, args.calibration_dir,
                                    confirm_camera_setup=args.confirm_camera_setup)
    index_of = {int(p[1].stem): i for i, p in enumerate(session.pairs)}
    start_ns = session.pairs[0][0]
    segments = load_segments(args.vo_dir)

    graph, segment_of, vo_pose, keyframes = PoseGraph(), {}, {}, []
    for number, segment in segments.items():
        chosen = list(range(0, len(segment['ids']), args.keyframe_step))
        if chosen[-1] != len(segment['ids']) - 1:
            chosen.append(len(segment['ids']) - 1)
        previous = None
        for position in chosen:
            frame, pose = segment['ids'][position], segment['poses'][position]
            graph.add_node(frame, pose)
            segment_of[frame], vo_pose[frame] = number, pose
            if previous is not None:
                gap = frame - previous
                # VO uncertainty grows with the number of frames composed.
                graph.add_edge(previous, frame, relative(vo_pose[previous], pose),
                               .005 * np.sqrt(gap), .02 * np.sqrt(gap), 'odometry')
            previous = frame
            index = index_of[frame]
            left, right = session.read_pair(index)
            features, right_features = session.detect(left), session.detect(right)
            points = session.stereo_points(index, features, right_features)
            if len(points) >= 20:
                keyframes.append(dict(frame=frame, time_s=(session.pairs[index][0] - start_ns) / 1e9,
                                      descriptor=thumbnail_descriptor(left), features=features, points=points))
    print(f'{len(graph.poses)} keyframe nodes from {len(segments)} segments; '
          f'{len(keyframes)} usable for place recognition', flush=True)

    loops, tried = detect_loops(keyframes, session.intrinsic, args.min_separation_s,
                                min_inliers=args.min_inliers)
    for loop in loops:
        graph.add_edge(keyframes[loop['a']]['frame'], keyframes[loop['b']]['frame'], loop['z'],
                       .02, .05, 'loop', robust=True)
    print(f'{len(loops)} verified loops out of {tried} candidates', flush=True)

    # Put loop-joined segments into one frame first, so relocalization can compare poses.
    graph.chain_initialize(segment_of)
    components_vo = graph.components()
    relocalized, reloc_tried = {}, 0
    if not args.no_relocalize and keyframes:
        posed = {frame for segment in segments.values() for frame in segment['ids']}
        component_index = {key: n for n, members in enumerate(components_vo) for key in members}
        unposed = [int(p[1].stem) for p in session.pairs if int(p[1].stem) not in posed][::args.reloc_step]
        for count, frame in enumerate(unposed):
            index = index_of[frame]
            left, right = session.read_pair(index)
            features, right_features = session.detect(left), session.detect(right)
            data = dict(frame=frame, time_s=(session.pairs[index][0] - start_ns) / 1e9,
                        descriptor=thumbnail_descriptor(left), features=features,
                        points=session.stereo_points(index, features, right_features))
            reloc_tried += 1
            links = consistent_links(
                find_links(data, keyframes, session.intrinsic, min_inliers=args.min_inliers),
                lambda k: graph.poses[keyframes[k]['frame']], lambda k: component_index[keyframes[k]['frame']])
            if links:
                first = links[0]
                graph.add_node(frame, graph.poses[keyframes[first[0]]['frame']] @ first[1])
                segment_of[frame] = -frame  # its own pseudo-segment: placed only through its edges
                for k, z, info in links:
                    temporal = info['mode'] == 'temporal'
                    graph.add_edge(keyframes[k]['frame'], frame, z, .01 if temporal else .02,
                                   .03 if temporal else .05, 'reloc_' + info['mode'], robust=True)
                relocalized[frame] = [dict(keyframe=keyframes[k]['frame'], **info) for k, _, info in links]
            if count % 200 == 0:
                print(f'Relocalization {count + 1}/{len(unposed)}: {len(relocalized)} frames placed', flush=True)
        print(f'Relocalized {len(relocalized)} of {reloc_tried} unposed frames', flush=True)

    components = graph.components()
    graph.chain_initialize(segment_of)
    initial = {key: pose.copy() for key, pose in graph.poses.items()}
    loop_edges = [e for e in graph.edges if e['kind'] == 'loop']

    def loop_errors(poses):
        values = [edge_error(poses[e['i']], poses[e['j']], e['z']) for e in loop_edges]
        return ([float(np.degrees(np.linalg.norm(v[:3]))) for v in values],
                [float(np.linalg.norm(v[3:])) for v in values])

    before_rot, before_trans = loop_errors(initial)
    history = graph.optimize()
    after_rot, after_trans = loop_errors(graph.poses)

    # Carry each keyframe's correction to the non-keyframe frames of its segment.
    rows = []
    component_of = {key: n for n, members in enumerate(components) for key in members}
    for number, segment in segments.items():
        anchor = None
        for frame, pose in zip(segment['ids'], segment['poses']):
            if frame in graph.poses:
                anchor = frame
            corrected = graph.poses[anchor] @ relative(vo_pose[anchor], pose)
            rows.append((frame, component_of[anchor], number, corrected[:3].ravel()))
    for frame in relocalized:
        rows.append((frame, component_of[frame], 'relocalized', graph.poses[frame][:3].ravel()))
    rows.sort(key=lambda row: row[0])
    output = Path(args.vo_dir) / 'loop_closure'
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'optimized_poses.csv').open('w') as stream:
        stream.write('source_frame_id,component,vo_segment,' +
                     ','.join(f'r{i}{j}' if j < 3 else f't{i}' for i in range(3) for j in range(4)) + '\n')
        for frame, component, number, values in rows:
            stream.write(f'{frame},{component},{number},' + ','.join(f'{v:.6f}' for v in values) + '\n')

    component_rows = []
    for n, members in enumerate(components):
        merged = sorted({segment_of[key] for key in members if segment_of[key] > 0})
        frames = [r for r in rows if r[1] == n]
        component_rows.append(dict(
            component=n, segments=merged, keyframes=len(members), posed_frames=len(frames),
            relocalized_frames=sum(1 for r in frames if r[2] == 'relocalized'),
            first_frame=frames[0][0], last_frame=frames[-1][0],
            loop_edges=sum(1 for e in loop_edges if e['i'] in members),
            # Sum per VO segment only: a jump across a time gap is not travelled path.
            path_length_m=sum(path_length([np.vstack([r[3].reshape(3, 4), [0, 0, 0, 1]])
                                           for r in frames if r[2] == number]) for number in merged)))
    component_rows.sort(key=lambda c: -c['posed_frames'])
    summary = dict(
        recording=str(session.root), calibration=str(Path(args.calibration_dir).resolve()),
        vo_dir=str(Path(args.vo_dir).resolve()), keyframe_step=args.keyframe_step,
        min_separation_s=args.min_separation_s, keyframe_nodes=len(graph.poses),
        place_recognition_keyframes=len(keyframes), loop_candidates_verified=tried, loops=len(loops),
        vo_segments=len(segments), components_after_loops=len(components_vo),
        unposed_frames_tried=reloc_tried, relocalized_frames=len(relocalized),
        relocalized_by_mode={mode: sum(any(l['mode'] == mode for l in links) for links in relocalized.values())
                             for mode in ['temporal', 'place_recognition']},
        posed_frames_vo=sum(len(s['ids']) for s in segments.values()), posed_frames_total=len(rows),
        total_frames=len(session.pairs), components_final=len(components),
        segments_joined=sum(len(c['segments']) - 1 for c in component_rows if c['segments']),
        loop_error_before=dict(rotation_deg_median=float(np.median(before_rot)) if loops else None,
                               translation_m_median=float(np.median(before_trans)) if loops else None),
        loop_error_after=dict(rotation_deg_median=float(np.median(after_rot)) if loops else None,
                              translation_m_median=float(np.median(after_trans)) if loops else None),
        cost_history=[float(h) for h in history], components=component_rows,
        note='No ground truth. Loop errors measure self-consistency, not accuracy. Segments in '
             'different components remain unconnected.')
    (output / 'relocalized.json').write_text(json.dumps({str(k): v for k, v in relocalized.items()}, indent=1))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'loops.json').write_text(json.dumps([dict(
        frame_a=keyframes[l['a']]['frame'], frame_b=keyframes[l['b']]['frame'],
        segment_a=segment_of[keyframes[l['a']]['frame']], segment_b=segment_of[keyframes[l['b']]['frame']],
        **{k: v for k, v in l.items() if k not in ['a', 'b', 'z']}, z=l['z'][:3].tolist()) for l in loops], indent=2))

    # Unconnected components have unrelated origins, so each gets its own panel; only
    # components that contain loops are drawn (others are unchanged by optimisation).
    looped = [c['component'] for c in component_rows if len(c['segments']) > 1 or c['loop_edges']][:4]
    figure, axes = plt.subplots(max(len(looped), 1), 2, figsize=(12, 5 * max(len(looped), 1)), squeeze=False)
    if not looped:
        for axis in axes[0]:
            axis.text(.5, .5, 'No verified loops: poses unchanged', ha='center', va='center')
            axis.set_axis_off()
    for row, n in zip(axes, looped):
        keys = components[n]
        for axis, poses, title in [(row[0], initial, 'before'), (row[1], graph.poses, 'after')]:
            for number in sorted({segment_of[k] for k in keys if segment_of[k] > 0}):
                xyz = np.array([poses[k][:3, 3] for k in keys if segment_of[k] == number])
                axis.plot(xyz[:, 0], xyz[:, 2], '.-', ms=3, lw=.9, label=f'VO segment {number}')
            extra = np.array([poses[k][:3, 3] for k in keys if segment_of[k] < 0]).reshape(-1, 3)
            if len(extra):
                axis.plot(extra[:, 0], extra[:, 2], 'x', ms=3, color='#c0392b', label='relocalized frames')
            for edge in loop_edges:
                if component_of[edge['i']] == n:
                    a, b = poses[edge['i']][:3, 3], poses[edge['j']][:3, 3]
                    axis.plot([a[0], b[0]], [a[2], b[2]], 'k-', lw=.6, alpha=.6)
            axis.set(title=f'Component {n} {title} optimisation (black: loop edges)',
                     xlabel='X (m)', ylabel='Z (m)', aspect='equal')
            axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output / 'before_after.png', dpi=110)
    print(json.dumps({k: v for k, v in summary.items() if k not in ['cost_history', 'components']}, indent=2))
    print('Largest components:', json.dumps(component_rows[:5], indent=1))


if __name__ == '__main__':
    main()
