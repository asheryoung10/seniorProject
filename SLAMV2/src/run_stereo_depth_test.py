from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from dataset import KittiDataset
from features import detect_orb, match_orb
from stereo import (
    draw_depth_points,
    estimate_sparse_stereo_depth,
    stereo_model_from_kitti_calibration,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run sparse stereo matching and depth estimation on one KITTI frame."
    )
    parser.add_argument(
        "--data-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Folder containing KITTI data. Default: parent Capstone Project Data folder.",
    )
    parser.add_argument("--sequence", default="00", help="KITTI sequence id.")
    parser.add_argument("--frame", type=int, default=0, help="Stereo frame index.")
    parser.add_argument("--nfeatures", type=int, default=3000, help="Maximum ORB features.")
    parser.add_argument("--max-matches", type=int, default=800, help="Raw left-right matches to test.")
    parser.add_argument(
        "--results-dir",
        default=str(Path(__file__).resolve().parents[1] / "results"),
        help="Output directory for visualization images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset = KittiDataset(args.data_root)
    calibration = dataset.load_calibration(args.sequence)
    stereo_model = stereo_model_from_kitti_calibration(calibration)

    left_image = dataset.load_left_image(args.sequence, args.frame)
    right_image = dataset.load_right_image(args.sequence, args.frame)

    left_keypoints, left_descriptors = detect_orb(left_image, nfeatures=args.nfeatures)
    right_keypoints, right_descriptors = detect_orb(right_image, nfeatures=args.nfeatures)
    raw_matches = match_orb(
        left_descriptors,
        right_descriptors,
        max_matches=args.max_matches,
    )

    depth_result = estimate_sparse_stereo_depth(
        left_keypoints,
        right_keypoints,
        raw_matches,
        stereo_model,
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    stereo_match_image = cv2.drawMatches(
        left_image,
        left_keypoints,
        right_image,
        right_keypoints,
        depth_result.filtered_matches[:150],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    match_output = results_dir / f"sequence_{args.sequence}_stereo_matches_{args.frame:06d}.png"
    depth_output = results_dir / f"sequence_{args.sequence}_sparse_depth_{args.frame:06d}.png"

    if not cv2.imwrite(str(match_output), stereo_match_image):
        raise RuntimeError(f"Failed to write {match_output}")

    draw_depth_points(
        left_image,
        left_keypoints,
        depth_result.filtered_matches,
        depth_result.depths_m,
        str(depth_output),
    )

    print(f"Sequence: {args.sequence}")
    print(f"Frame: {args.frame}")
    print(f"Focal length: {stereo_model.focal_length_px:.3f} px")
    print(f"Stereo baseline: {stereo_model.baseline_m:.6f} m")
    print(f"Left/right keypoints: {len(left_keypoints)} / {len(right_keypoints)}")
    print(f"Raw left-right matches: {len(raw_matches)}")
    print(f"Filtered stereo matches: {len(depth_result.filtered_matches)}")

    if len(depth_result.depths_m) > 0:
        print(f"Median disparity: {np.median(depth_result.disparities):.3f} px")
        print(f"Median depth: {np.median(depth_result.depths_m):.3f} m")
        print(f"Depth range: {np.min(depth_result.depths_m):.3f} m to {np.max(depth_result.depths_m):.3f} m")

    print(f"Saved stereo matches: {match_output}")
    print(f"Saved sparse depth: {depth_output}")


if __name__ == "__main__":
    main()
