from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from dataset import KittiDataset
from features import detect_orb, match_orb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the first KITTI ORB feature detection/matching test."
    )
    parser.add_argument(
        "--data-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Folder containing KITTI data. Default: parent Capstone Project Data folder.",
    )
    parser.add_argument("--sequence", default="00", help="KITTI sequence id.")
    parser.add_argument("--frame-a", type=int, default=0, help="First left frame index.")
    parser.add_argument("--frame-b", type=int, default=1, help="Second left frame index.")
    parser.add_argument("--nfeatures", type=int, default=2000, help="Maximum ORB features.")
    parser.add_argument("--max-matches", type=int, default=100, help="Matches to draw.")
    parser.add_argument(
        "--results-dir",
        default=str(Path(__file__).resolve().parents[1] / "results"),
        help="Output directory for visualization images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset = KittiDataset(args.data_root)
    sequence = dataset.sequence(args.sequence)
    left_paths = dataset.left_image_paths(args.sequence)
    right_paths = dataset.right_image_paths(args.sequence)

    image_a = dataset.load_left_image(args.sequence, args.frame_a)
    image_b = dataset.load_left_image(args.sequence, args.frame_b)

    keypoints_a, descriptors_a = detect_orb(image_a, nfeatures=args.nfeatures)
    keypoints_b, descriptors_b = detect_orb(image_b, nfeatures=args.nfeatures)
    matches = match_orb(descriptors_a, descriptors_b, max_matches=args.max_matches)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    keypoint_image = cv2.drawKeypoints(
        image_a,
        keypoints_a,
        None,
        color=(0, 255, 0),
        flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS,
    )
    match_image = cv2.drawMatches(
        image_a,
        keypoints_a,
        image_b,
        keypoints_b,
        matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    keypoint_output = results_dir / f"sequence_{args.sequence}_orb_keypoints_{args.frame_a:06d}.png"
    match_output = (
        results_dir
        / f"sequence_{args.sequence}_orb_matches_{args.frame_a:06d}_{args.frame_b:06d}.png"
    )

    if not cv2.imwrite(str(keypoint_output), keypoint_image):
        raise RuntimeError(f"Failed to write {keypoint_output}")

    if not cv2.imwrite(str(match_output), match_image):
        raise RuntimeError(f"Failed to write {match_output}")

    print(f"Available sequences: {', '.join(dataset.find_sequences())}")
    print(f"Sequence directory: {sequence.sequence_dir}")
    print(f"Calibration file: {sequence.calib_file}")
    print(f"Pose file: {sequence.poses_file}")
    print(f"Left/right image count: {len(left_paths)} / {len(right_paths)}")
    print(f"Frame {args.frame_a} keypoints: {len(keypoints_a)}")
    print(f"Frame {args.frame_b} keypoints: {len(keypoints_b)}")
    print(f"Drawn matches: {len(matches)}")
    print(f"Saved keypoints: {keypoint_output}")
    print(f"Saved matches: {match_output}")


if __name__ == "__main__":
    main()
