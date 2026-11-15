"""Audit a stereo calibration recording, detect the target, fit, validate on held-out time.

Checkerboard (previous 4x4 board):
    python3 src/run_stereo_calibration.py --data-root DIR --output OUT \
        --target checkerboard --inner-corners 4x4 --square-size-m 0.0395

ChArUco (recommended, see RECALIBRATION_PLAN.md):
    python3 src/run_stereo_calibration.py --data-root DIR --output OUT \
        --target charuco --charuco-squares 11x8 --square-size-m 0.030 --marker-size-m 0.022

The recording is cut into --segments equal time bins; bins listed in
--validation-segments are never used for fitting. Every distortion model is fitted
with and without joint stereo refinement, and the variant with the lowest held-out
stereo transfer error is written as stereo_calibration.json. The measured baseline
is reported against, never fitted to or used for rescaling.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from calibration import (DISTORTION_MODELS, fit_stereo_variant, stereo_transfer_errors,
                         transfer_summary, vertical_errors)
from calibration_targets import add_target_arguments, read_stereo_export, target_from_args


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f'Cannot write {path}')


def describe_view(target, ids, pixels, size):
    """Position, size, tilt and in-plane angle of one view, for diverse view selection."""
    board = target.object_points(ids)[:, :2].astype(np.float64)
    homography, _ = cv2.findHomography(board, pixels.astype(np.float64))
    if homography is None:
        return None
    hull = cv2.convexHull(pixels.astype(np.float32))
    area = cv2.contourArea(hull) / (size[0] * size[1])
    centre = board.mean(axis=0)
    step = target.square_size_m
    mapped = cv2.perspectiveTransform(np.array([[centre, centre + [step, 0], centre + [0, step]]]),
                                      homography)[0]
    along_x, along_y = mapped[1] - mapped[0], mapped[2] - mapped[0]
    spacing = float(np.sqrt(abs(along_x[0] * along_y[1] - along_x[1] * along_y[0])))
    extent = float(np.ptp(board, axis=0).max())
    perspective = homography[2, :2] / homography[2, 2] * extent
    angle = np.arctan2(along_x[1], along_x[0])
    feature = np.array([*(pixels.mean(axis=0) / np.array(size)), np.sqrt(area),
                        *perspective, np.cos(angle), np.sin(angle)])
    return feature, float(area), spacing


def select_diverse(features, maximum):
    features = np.asarray(features)
    scale = np.maximum(np.std(features, axis=0), [.12, .12, .08, .15, .15, .3, .3])
    normalized = features / scale
    selected = [int(np.argmax(features[:, 2]))]
    distances = np.full(len(features), np.inf)
    for _ in range(min(maximum, len(features)) - 1):
        distances = np.minimum(distances, np.sum((normalized - normalized[selected[-1]]) ** 2, axis=1))
        distances[selected] = -1
        selected.append(int(np.argmax(distances)))
    return sorted(selected)


def stats(values):
    values = np.asarray(values)
    return dict(median_px=float(np.median(values)), p95_px=float(np.percentile(values, 95)),
                rms_px=float(np.sqrt(np.mean(values ** 2))))


def titled(image, title):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    bar = np.full((34, image.shape[1], 3), 245, np.uint8)
    cv2.putText(bar, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    return cv2.vconcat([bar, image])


def draw_points(image, pixels, colour=(40, 200, 70)):
    draw = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for x, y in pixels:
        cv2.circle(draw, (int(round(x)), int(round(y))), 3, colour, 1, cv2.LINE_AA)
    return draw


def coverage(views, size, grid=(8, 5)):
    """Corner counts on a coarse image grid; the outer ring decides edge distortion."""
    counts = np.zeros(grid[::-1], int)
    for _, pixels in views:
        cells = np.minimum((pixels / np.array(size) * grid).astype(int), np.array(grid) - 1)
        np.add.at(counts, (cells[:, 1], cells[:, 0]), 1)
    ring = np.ones_like(counts, bool)
    ring[1:-1, 1:-1] = False
    return counts, dict(cells_with_5plus_corners=float(np.mean(counts >= 5)),
                        outer_ring_cells_with_5plus_corners=float(np.mean(counts[ring] >= 5)),
                        grid=list(grid))


def coverage_image(counts, title):
    scaled = (255 * np.log1p(counts) / max(np.log1p(counts.max()), 1e-9)).astype(np.uint8)
    image = cv2.applyColorMap(cv2.resize(scaled, (320, 200), interpolation=cv2.INTER_NEAREST),
                              cv2.COLORMAP_VIRIDIS)
    cell_w, cell_h = 320 // counts.shape[1], 200 // counts.shape[0]
    for (row, column), value in np.ndenumerate(counts):
        cv2.putText(image, str(value), (column * cell_w + 4, row * cell_h + cell_h // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1, cv2.LINE_AA)
    return titled(image, title)


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True)
    add_target_arguments(parser)
    parser.add_argument('--measured-baseline-m', type=float, default=.10)
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--max-views', type=int, default=60)
    parser.add_argument('--segments', type=int, default=10)
    parser.add_argument('--validation-segments', default='2,7')
    parser.add_argument('--distortion-models', default=','.join(DISTORTION_MODELS))
    parser.add_argument('--min-spacing-px', type=float, default=6)
    args = parser.parse_args()
    target = target_from_args(args)
    models = args.distortion_models.split(',')
    held_out = {int(value) for value in args.validation_segments.split(',')}
    if (args.stride < 1 or args.max_views < 15 or args.measured_baseline_m <= 0 or
            not held_out or max(held_out) >= args.segments or any(m not in DISTORTION_MODELS for m in models)):
        parser.error('Check stride, max views (>= 15), baseline, segments and distortion model names')
    cv2.setNumThreads(2)
    root, output = Path(args.data_root).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    pairs, missing = read_stereo_export(root)
    sampled = pairs[::args.stride]
    start, stop = pairs[0][0], pairs[-1][0]
    size, records, rows = None, [], []
    for index, (timestamp, lp, rp) in enumerate(sampled):
        images = [cv2.imread(str(path), 0) for path in [lp, rp]]
        if any(image is None for image in images):
            raise RuntimeError(f'Cannot decode pair {lp.name}')
        if images[0].shape != images[1].shape or (size and images[0].shape[::-1] != size):
            raise ValueError('Image dimensions differ between cameras or frames')
        size = images[0].shape[::-1]
        segment = min(int(args.segments * (timestamp - start) / max(stop - start, 1)), args.segments - 1)
        record = dict(frame_id=int(lp.stem), timestamp=timestamp, segment=segment,
                      split='validation' if segment in held_out else 'train', lp=lp, rp=rp, views={})
        for side, image in zip(['left', 'right'], images):
            detection = target.detect(image)
            if detection is None:
                continue
            described = describe_view(target, *detection, size)
            if described is None or described[2] < args.min_spacing_px or described[1] < .002:
                continue
            record['views'][side] = (detection, described)
        if len(record['views']) == 2:
            paired = target.pair(record['views']['left'][0], record['views']['right'][0])
            if paired is not None and len(paired[0]) >= max(target.min_corners, 6):
                record['stereo'] = paired
        records.append(record)
        rows.append(dict(frame_id=record['frame_id'], timestamp=timestamp, segment=segment,
                         split=record['split'],
                         left_corners=len(record['views']['left'][0][0]) if 'left' in record['views'] else 0,
                         right_corners=len(record['views']['right'][0][0]) if 'right' in record['views'] else 0,
                         stereo_common_corners=len(record['stereo'][0]) if 'stereo' in record else 0))
        if index % 40 == 0:
            print(f'Detection {index + 1}/{len(sampled)}', flush=True)
    with (output / 'detection_audit.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'detections.json').write_text(json.dumps([dict(
        frame_id=r['frame_id'], split=r['split'],
        **{side: dict(ids=v[0][0].tolist(), pixels=np.round(v[0][1], 3).tolist()) for side, v in r['views'].items()})
        for r in records if r['views']]))

    train = [r for r in records if r['split'] == 'train']
    validation = [r for r in records if r['split'] == 'validation']
    mono = {}
    for side in ['left', 'right']:
        candidates = [r for r in train if side in r['views']]
        chosen = select_diverse([r['views'][side][1][0] for r in candidates], args.max_views) if candidates else []
        mono[side] = [candidates[i]['views'][side][0] for i in chosen]
    stereo_candidates = [r for r in train if 'stereo' in r]
    stereo_train = [stereo_candidates[i] for i in select_diverse(
        [r['views']['left'][1][0] for r in stereo_candidates], args.max_views)] if stereo_candidates else []
    validation_candidates = [r for r in validation if 'stereo' in r]
    stereo_validation = [validation_candidates[i] for i in select_diverse(
        [r['views']['left'][1][0] for r in validation_candidates], 40)] if validation_candidates else []
    audit = dict(available_pairs=len(pairs), missing_pairs=missing, sampled_pairs=len(sampled),
                 image_size=list(size), duration_s_assuming_ns=(stop - start) / 1e9,
                 target=target.describe(), segments=args.segments, validation_segments=sorted(held_out),
                 left_views_detected=sum('left' in r['views'] for r in records),
                 right_views_detected=sum('right' in r['views'] for r in records),
                 stereo_views_train_available=len(stereo_candidates),
                 stereo_views_validation_available=len(validation_candidates),
                 mono_views_selected=dict(left=len(mono['left']), right=len(mono['right'])),
                 stereo_views_selected=dict(train=len(stereo_train), validation=len(stereo_validation)))
    (output / 'data_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    if min(len(mono['left']), len(mono['right']), len(stereo_train)) < 15 or len(stereo_validation) < 5:
        raise RuntimeError('Need >= 15 training views per camera and stereo, and >= 5 held-out stereo views; '
                           'audit saved, calibration not attempted')

    def stereo_lists(views):
        return ([target.object_points(r['stereo'][0]) for r in views],
                [r['stereo'][1] for r in views], [r['stereo'][2] for r in views])

    train_lists, validation_lists = stereo_lists(stereo_train), stereo_lists(stereo_validation)
    mono_lists = {side: ([target.object_points(ids) for ids, _ in views], [px for _, px in views])
                  for side, views in mono.items()}
    candidates, fits = [], {}
    for model in models:
        for joint in [False, True]:
            name = f'{model}{"+joint" if joint else "+fixed_intrinsics"}'
            try:
                fit = fit_stereo_variant(mono_lists['left'], mono_lists['right'], train_lists, size, model, joint)
            except cv2.error as error:
                candidates.append(dict(variant=name, error=str(error).strip().splitlines()[-1]))
                continue
            fits[name] = fit
            vertical = np.concatenate([vertical_errors(np.asarray(l, np.float32).reshape(-1, 1, 2),
                                                       np.asarray(r, np.float32).reshape(-1, 1, 2), fit)
                                       for l, r in zip(*validation_lists[1:])])
            candidates.append(dict(
                variant=name, left_rms_px=fit['left_rms_px'], right_rms_px=fit['right_rms_px'],
                stereo_rms_px=fit['stereo_rms_px'], baseline_m=float(np.linalg.norm(fit['T_right_from_left_m'])),
                rejected_mono_views=dict(left=len(fit['rejected_left_mono_views']),
                                         right=len(fit['rejected_right_mono_views'])),
                held_out_transfer=transfer_summary(*stereo_transfer_errors(fit, *validation_lists)),
                held_out_rectified_vertical=stats(vertical)))
            print(json.dumps(candidates[-1]), flush=True)
    scored = [c for c in candidates if 'held_out_transfer' in c]
    if not scored:
        raise RuntimeError('Every calibration variant failed')
    best = min(scored, key=lambda c: c['held_out_transfer']['rms_px'])
    calibration = fits[best['variant']]
    baseline = best['baseline_m']
    difference = abs(baseline - args.measured_baseline_m) / args.measured_baseline_m
    counts = {side: coverage(views, size) for side, views in mono.items()}
    transfer, vertical = best['held_out_transfer'], best['held_out_rectified_vertical']
    warnings = ['Held-out views come from the same recording; also run validate_metric_depth.py '
                'and check_disparity_offset.py on separate captures.']
    if difference > .03:
        warnings.append(f'Baseline differs from the caliper measurement by {100 * difference:.1f}% (> 3%).')
    if vertical['p95_px'] > 1:
        warnings.append('Held-out rectified vertical p95 exceeds 1 px.')
    if transfer['horizontal_bias_px'] is not None and abs(transfer['horizontal_bias_px']) > .5:
        warnings.append(f'Held-out horizontal transfer bias {transfer["horizontal_bias_px"]:+.2f} px '
                        '(disparity offset) exceeds 0.5 px.')
    for side, (_, cover) in counts.items():
        if cover['outer_ring_cells_with_5plus_corners'] < .75:
            warnings.append(f'{side} camera: weak edge coverage '
                            f'({100 * cover["outer_ring_cells_with_5plus_corners"]:.0f}% of outer cells).')
    if calibration['P_rect_right'][0, 3] > 0:
        warnings.append('File labels give negative left-minus-right disparity after rectification; '
                        'confirm which physical camera writes left/.')
    translation = calibration['T_right_from_left_m'].ravel()
    summary = dict(**audit, distortion_models=models, candidates=candidates, chosen_variant=best['variant'],
                   selection_rule='lowest held-out stereo transfer RMS',
                   baseline_estimate_m=baseline, baseline_measured_m=args.measured_baseline_m,
                   baseline_difference_percent=100 * difference,
                   held_out_transfer=transfer, held_out_rectified_vertical=vertical,
                   coverage=dict(left=counts['left'][1], right=counts['right'][1]),
                   right_camera_center_in_left_m=(-calibration['R_right_from_left'].T @ translation).tolist(),
                   train_frame_ids=[r['frame_id'] for r in stereo_train],
                   validation_frame_ids=[r['frame_id'] for r in stereo_validation],
                   status='calibration_not_yet_depth_validated', warnings=warnings)
    model = {key: serial(value) for key, value in calibration.items()}
    model.update(target=target.describe(), square_size_m=target.square_size_m, image_size=list(size),
                 units='meters', source=str(root), input_image_state='raw',
                 expected_baseline_m=args.measured_baseline_m, status=summary['status'],
                 train_frame_ids=summary['train_frame_ids'])
    (output / 'stereo_calibration.json').write_text(json.dumps(model, indent=2) + '\n')
    (output / 'calibration_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (output / 'validation_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['frame_id', 'corners', 'rectified_vertical_median_px',
                                                    'rectified_vertical_p95_px', 'transfer_rms_px'])
        writer.writeheader()
        for r, obj, left, right in zip(stereo_validation, *validation_lists):
            values = vertical_errors(left.reshape(-1, 1, 2), right.reshape(-1, 1, 2), calibration)
            to_right, to_left = stereo_transfer_errors(calibration, [obj], [left], [right])
            writer.writerow(dict(frame_id=r['frame_id'], corners=len(obj),
                                 rectified_vertical_median_px=float(np.median(values)),
                                 rectified_vertical_p95_px=float(np.percentile(values, 95)),
                                 transfer_rms_px=transfer_summary(to_right, to_left)['rms_px']))
    maps = [cv2.initUndistortRectifyMap(calibration[f'K_{s}'], calibration[f'D_{s}'], calibration[f'R_rect_{s}'],
                                        calibration[f'P_rect_{s}'], size, cv2.CV_32FC1) for s in ['left', 'right']]
    np.savez_compressed(output / 'rectification_maps.npz', left_x=maps[0][0], left_y=maps[0][1],
                        right_x=maps[1][0], right_y=maps[1][1])
    # Show the held-out view with the largest board, not the smallest residual.
    sample = max(stereo_validation, key=lambda r: r['views']['left'][1][1])
    il, ir = cv2.imread(str(sample['lp']), 0), cv2.imread(str(sample['rp']), 0)
    save_image(output / 'target_detection.png', cv2.hconcat([
        titled(draw_points(il, sample['stereo'][1]), f'Left frame {sample["frame_id"]}: {len(sample["stereo"][0])} common corners'),
        titled(draw_points(ir, sample['stereo'][2]), 'Right: same corner IDs')]))
    raw = cv2.cvtColor(cv2.hconcat([il, ir]), cv2.COLOR_GRAY2BGR)
    rect = cv2.cvtColor(cv2.hconcat([cv2.remap(il, *maps[0], cv2.INTER_LINEAR),
                                     cv2.remap(ir, *maps[1], cv2.INTER_LINEAR)]), cv2.COLOR_GRAY2BGR)
    for y in range(25, size[1], 30):
        cv2.line(raw, (0, y), (raw.shape[1] - 1, y), (40, 200, 70), 1)
        cv2.line(rect, (0, y), (rect.shape[1] - 1, y), (40, 200, 70), 1)
    save_image(output / 'rectification_before_after.png', cv2.vconcat([
        titled(raw, 'Before: raw left / right (held-out view)'),
        titled(rect, f'After: rectified with {best["variant"]}; horizontal guides')]))
    save_image(output / 'coverage.png', cv2.hconcat([
        coverage_image(counts['left'][0], 'Left: corners per cell (training)'),
        coverage_image(counts['right'][0], 'Right: corners per cell (training)')]))
    print(json.dumps({k: summary[k] for k in ['chosen_variant', 'baseline_estimate_m', 'baseline_difference_percent',
                                              'held_out_transfer', 'held_out_rectified_vertical', 'coverage',
                                              'warnings']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
