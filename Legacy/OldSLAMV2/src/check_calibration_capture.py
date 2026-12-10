"""Quick go/no-go check of a calibration recording, meant to run on site right after capture.

    python3 src/check_calibration_capture.py --data-root ~/Downloads/stereo_calib_YYYYMMDD \
        --target charuco --charuco-squares 11x8 --square-size-m 0.030 --marker-size-m 0.022

It only detects the target (no calibration), then reports what is missing against the
capture rules in RECALIBRATION_PLAN.md, in plain instructions ("add views near the
top-left of the right camera"). Thresholds were checked on rendered views of this rig:
a perspective value of 0.15 is roughly a 20 degree tilt; board area 0.17 is ~0.55 m.
These hold for the 33 x 24 cm ChArUco board in the plan. The perspective value scales
with board size, so a small board (e.g. the old 16 cm 4x4) reads less tilted than it is.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calibration_targets import add_target_arguments, read_stereo_export, target_from_args
from run_stereo_calibration import coverage, describe_view

GRID = (8, 5)
CELL_NAMES = {(0, 0): 'top-left corner', (GRID[0] - 1, 0): 'top-right corner',
              (0, GRID[1] - 1): 'bottom-left corner', (GRID[0] - 1, GRID[1] - 1): 'bottom-right corner'}


def cell_name(column, row):
    if (column, row) in CELL_NAMES:
        return CELL_NAMES[(column, row)]
    vertical = 'top' if row == 0 else 'bottom' if row == GRID[1] - 1 else 'middle'
    horizontal = 'left' if column == 0 else 'right' if column == GRID[0] - 1 else 'centre'
    return f'{vertical}-{horizontal} edge'


def assess(records, size, min_stereo_views=80):
    """records: [(left view or None, right view or None, stereo corner count)]; view = (ids, pixels, feature, area)."""
    problems, report = [], {}
    stereo = [r for r in records if r[2] >= 6]
    report['stereo_views'] = len(stereo)
    if len(stereo) < min_stereo_views:
        problems.append(f'Only {len(stereo)} views with the board in both cameras; record at least '
                        f'{min_stereo_views} (move the board, pause ~1 s per pose).')
    for side, column in [('left', 0), ('right', 1)]:
        views = [r[column] for r in records if r[column] is not None]
        report[f'{side}_views'] = len(views)
        if not views:
            problems.append(f'The board was never detected in the {side} camera.')
            continue
        counts, summary = coverage([(ids, px) for ids, px, _, _ in views], size, GRID)
        report[f'{side}_coverage'] = summary
        weak = sorted({cell_name(c, r) for (r, c), n in np.ndenumerate(counts)
                       if n < 5 and (r in (0, GRID[1] - 1) or c in (0, GRID[0] - 1))})
        if summary['outer_ring_cells_with_5plus_corners'] < .75:
            problems.append(f'{side} camera: too few corners near the image border; add views with the '
                            f'board partly at the {", ".join(weak[:6])}.')
        features = np.array([f for _, _, f, _ in views])
        areas = np.array([a for _, _, _, a in views])
        report[f'{side}_board_area_range'] = [float(areas.min()), float(areas.max())]
        if areas.max() < .35:
            problems.append(f'{side} camera: no close views; bring the board near (~0.3 m) so it fills '
                            'most of the image.')
        if areas.min() > .08:
            problems.append(f'{side} camera: no far views; include views around 0.8-1 m.')
        tilts = {'tilted left/right': features[:, 3], 'tilted up/down': features[:, 4]}
        for label, values in tilts.items():
            positive, negative = int(np.sum(values > .15)), int(np.sum(values < -.15))
            report[f'{side}_{label.replace(" ", "_").replace("/", "_")}'] = [negative, positive]
            if min(positive, negative) < 5:
                problems.append(f'{side} camera: few views {label} by more than ~20 degrees in both '
                                f'directions ({negative} / {positive}); add about 5 each way.')
        angles = np.degrees(np.arctan2(features[:, 6], features[:, 5]))
        if np.ptp(np.mod(angles + 180, 360) - 180) < 40:
            problems.append(f'{side} camera: the board is always held at the same roll; rotate it in '
                            'the image plane by ~30-45 degrees in some views.')
    return problems, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--min-stereo-views', type=int, default=80)
    parser.add_argument('--output')
    add_target_arguments(parser)
    args = parser.parse_args()
    target = target_from_args(args)
    pairs, missing = read_stereo_export(args.data_root)
    intervals = np.diff([p[0] for p in pairs]) / 1e6
    records, size = [], None
    for _, lp, rp in pairs[::args.stride]:
        images = [cv2.imread(str(p), 0) for p in (lp, rp)]
        size = images[0].shape[::-1]
        views, detections = [], []
        for image in images:
            detection = target.detect(image)
            described = describe_view(target, *detection, size) if detection is not None else None
            usable = described is not None and described[2] >= 6
            views.append((*detection, described[0], described[1]) if usable else None)
            detections.append(detection if usable else None)
        paired = target.pair(*detections) if all(detections) else None
        records.append((views[0], views[1], 0 if paired is None else len(paired[0])))
    problems, report = assess(records, size, args.min_stereo_views)
    report.update(pairs=len(pairs), missing_pairs=missing, sampled=len(records),
                  frame_interval_ms_median=float(np.median(intervals)) if len(intervals) else None,
                  target=target.describe(), verdict='GO' if not problems else 'RESHOOT', problems=problems)
    if len(intervals) and np.median(intervals) > 50:
        report['note'] = 'Frame rate below 20 fps; fine for calibration if the board is held still.'
    print(f'Verdict: {report["verdict"]}  ({report["stereo_views"]} stereo views in {len(records)} sampled pairs)')
    for problem in problems:
        print(' -', problem)
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
