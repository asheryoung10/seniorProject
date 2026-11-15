from __future__ import annotations

import cv2
import numpy as np


def detect_orb(
    image: np.ndarray,
    nfeatures: int = 2000,
    fast_threshold: int = 20,
) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    """Find ORB keypoints and compute descriptors for one image.

    Detection answers: "which pixels are repeatable feature points?"
    Description answers: "what does the small patch around each point look like?"

    ORB uses FAST-like corner detection, then builds a binary descriptor. Those
    binary descriptors can be compared quickly with Hamming distance.

    fast_threshold is the minimum intensity difference (0-255) a FAST corner
    needs. OpenCV's default 20 finds very few corners in dark, low-contrast frames.
    """

    orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=fast_threshold)
    keypoints, descriptors = orb.detectAndCompute(image, None)

    if descriptors is None:
        descriptors = np.empty((0, 32), dtype=np.uint8)

    return keypoints, descriptors


def detect_orb_bucketed(
    image: np.ndarray,
    nfeatures: int = 2000,
    grid: tuple[int, int] = (4, 8),
    oversample: int = 3,
    fast_threshold: int = 20,
) -> tuple[list[cv2.KeyPoint], np.ndarray]:
    """ORB spread evenly over the image (bucketing), as KITTI VO methods and ORB-SLAM do.

    Plain ORB keeps the globally strongest corners, which cluster on high-texture areas
    (foliage) and leave large parts of the image empty; motion estimated from clustered
    features is poorly conditioned, especially in rotation. Here ORB detects
    `oversample` times more corners, each of grid[0] x grid[1] cells keeps its strongest
    nfeatures / cells, and descriptors are computed for the kept ones only.
    """
    orb = cv2.ORB_create(nfeatures=nfeatures * oversample, fastThreshold=fast_threshold)
    keypoints = orb.detect(image, None)
    if not keypoints:
        return [], np.empty((0, 32), dtype=np.uint8)
    rows, cols = grid
    height, width = image.shape[:2]
    per_cell = max(1, nfeatures // (rows * cols))
    cells = {}
    for keypoint in keypoints:
        x, y = keypoint.pt
        cells.setdefault((min(int(y * rows / height), rows - 1), min(int(x * cols / width), cols - 1)),
                         []).append(keypoint)
    kept = [k for members in cells.values()
            for k in sorted(members, key=lambda k: -k.response)[:per_cell]]
    kept, descriptors = orb.compute(image, kept)
    if descriptors is None:
        return [], np.empty((0, 32), dtype=np.uint8)
    return list(kept), descriptors


def match_orb(
    descriptors_a: np.ndarray,
    descriptors_b: np.ndarray,
    max_matches: int = 100,
) -> list[cv2.DMatch]:
    """Match ORB descriptors between two images.

    crossCheck=True keeps only mutual best matches. This is not enough for
    visual odometry yet, but it is a clean first filter before RANSAC.
    """

    if len(descriptors_a) == 0 or len(descriptors_b) == 0:
        return []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(descriptors_a, descriptors_b)
    matches = sorted(matches, key=lambda match: match.distance)
    return matches[:max_matches]
