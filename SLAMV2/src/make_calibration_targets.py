"""Write exact-scale printable PDFs of the recalibration targets (RECALIBRATION_PLAN.md).

    python3 src/make_calibration_targets.py --output calibration_targets

Print at "Actual size" / 100% (no "fit to page"). Each sheet has a 10 cm scale bar:
measure it, then measure the squares (and ChArUco markers) with calipers and pass the
measured values to the calibration and depth-validation scripts.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PAPER_CM = {'A3': (42.0, 29.7), 'A2': (59.4, 42.0)}


def sheet(paper):
    width, height = PAPER_CM[paper]
    figure = plt.figure(figsize=(width / 2.54, height / 2.54))
    axis = figure.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, width)
    axis.set_ylim(height, 0)  # y down, centimetres
    axis.set_axis_off()
    return figure, axis, width, height


def annotate(axis, width, height, lines):
    axis.add_patch(Rectangle((1.0, height - 1.6), 10.0, .35, color='black'))
    axis.text(1.0, height - 1.8, '10.0 cm scale bar: check after printing', fontsize=7, va='bottom')
    axis.text(width - 1.0, height - 1.8, '\n'.join(lines), fontsize=7, ha='right', va='bottom')


def checkerboard(paper, inner, square_cm, output):
    figure, axis, width, height = sheet(paper)
    columns, rows = inner[0] + 1, inner[1] + 1
    board_w, board_h = columns * square_cm, rows * square_cm
    if board_w > width - 2 or board_h > height - 3:
        raise ValueError('Board does not fit the paper with margins')
    x0, y0 = (width - board_w) / 2, (height - 2.2 - board_h) / 2
    for row in range(rows):
        for column in range(columns):
            if (row + column) % 2 == 0:
                axis.add_patch(Rectangle((x0 + column * square_cm, y0 + row * square_cm),
                                         square_cm, square_cm, color='black', lw=0))
    annotate(axis, width, height, [
        f'Checkerboard {inner[0]}x{inner[1]} inner corners, {square_cm * 10:.0f} mm squares ({paper})',
        f'--target checkerboard --inner-corners {inner[0]}x{inner[1]} --square-size-m <measured>'])
    figure.savefig(output)
    plt.close(figure)


def charuco(paper, squares, square_cm, marker_cm, dictionary, output):
    figure, axis, width, height = sheet(paper)
    board = cv2.aruco.CharucoBoard(squares, square_cm / 100, marker_cm / 100,
                                   cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
    pixels_per_cm = 100
    image = board.generateImage((round(squares[0] * square_cm * pixels_per_cm),
                                 round(squares[1] * square_cm * pixels_per_cm)), marginSize=0)
    board_w, board_h = squares[0] * square_cm, squares[1] * square_cm
    x0, y0 = (width - board_w) / 2, (height - 2.2 - board_h) / 2
    axis.imshow(image, cmap='gray', vmin=0, vmax=255, interpolation='nearest',
                extent=(x0, x0 + board_w, y0 + board_h, y0))
    annotate(axis, width, height, [
        f'ChArUco {squares[0]}x{squares[1]} squares, {square_cm * 10:.0f} mm squares, '
        f'{marker_cm * 10:.0f} mm markers, {dictionary} ({paper})',
        f'--target charuco --charuco-squares {squares[0]}x{squares[1]} --square-size-m <measured> '
        f'--marker-size-m <measured> --aruco-dictionary {dictionary}'])
    figure.savefig(output)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', default='calibration_targets')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    charuco('A3', (11, 8), 3.0, 2.2, 'DICT_5X5_100', output / 'charuco_11x8_30mm_22mm_5x5_A3.pdf')
    checkerboard('A2', (7, 5), 6.0, output / 'distance_checkerboard_7x5_60mm_A2.pdf')
    checkerboard('A3', (7, 5), 4.2, output / 'distance_checkerboard_7x5_42mm_A3_upto_2m.pdf')
    print('\n'.join(sorted(str(p) for p in output.glob('*.pdf'))))


if __name__ == '__main__':
    main()
