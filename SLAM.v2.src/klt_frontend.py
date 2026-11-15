"""KLT (pyramidal Lucas-Kanade) front end: Shi-Tomasi corners tracked instead of re-matched.

Stereo: each left corner is tracked into the right image of the same rectified pair,
kept only if the reverse track returns within 0.5 px, the rows agree within 1.5 px, and
the signed triangulation passes the same checks as export_session.triangulate_matches
(depth window, both cameras in front, reprojection <= 1.5 px). No abs(disparity).
Temporal: corners that have 3D points are tracked from a reference frame into the new
frame with the same forward-backward check, then PnP uses the VO gates.

On stereo_export 2/3 (every 5th pair) this accepted 66% / 58% of pairs versus 60% / 33%
for ORB descriptor matching, with poses agreeing with ORB within ~2-3 cm and 0.2 deg
where both succeeded. ORB is still used for keyframe descriptors and loop closure.
"""

import cv2
import numpy as np

from odometry import estimate_motion

LK = dict(winSize=(21, 21), maxLevel=4,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))


def track(source, target, points, max_backtrack_px=.5):
    """Forward-backward LK. Returns tracked positions (N, 2) and a validity mask."""
    if len(points) == 0:
        return np.empty((0, 2), np.float32), np.zeros(0, bool)
    start = np.asarray(points, np.float32).reshape(-1, 1, 2)
    forward, ok_forward, _ = cv2.calcOpticalFlowPyrLK(source, target, start, None, **LK)
    backward, ok_backward, _ = cv2.calcOpticalFlowPyrLK(target, source, forward, None, **LK)
    returned = np.linalg.norm((backward - start).reshape(-1, 2), axis=1)
    valid = (ok_forward.ravel() == 1) & (ok_backward.ravel() == 1) & (returned < max_backtrack_px)
    return forward.reshape(-1, 2), valid


class KltFrontEnd:
    name = 'klt_shi_tomasi'

    def __init__(self, projection_left, projection_right, max_depth_m=10.0, max_corners=1500):
        self.pl = np.asarray(projection_left, float)
        self.pr = np.asarray(projection_right, float)
        self.max_depth_m, self.max_corners = float(max_depth_m), max_corners
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def prepare(self, left, right):
        """Equalized left image, its corners and {corner index: 3D point in this camera}."""
        left, right = self.clahe.apply(left), self.clahe.apply(right)
        found = cv2.goodFeaturesToTrack(left, self.max_corners, .005, 7)
        corners = np.empty((0, 2), np.float32) if found is None else found.reshape(-1, 2)
        return dict(image=left, corners=corners, points=self.stereo(left, right, corners))

    def stereo(self, left, right, corners):
        tracked, valid = track(left, right, corners)
        valid &= np.abs(corners[:, 1] - tracked[:, 1]) <= 1.5
        indices = np.flatnonzero(valid)
        if not len(indices):
            return {}
        homogeneous = cv2.triangulatePoints(self.pl, self.pr, corners[indices].T.astype(float),
                                            tracked[indices].T.astype(float))
        points = {}
        for index, h in zip(indices, homogeneous.T):
            if abs(h[3]) < 1e-9:
                continue
            point = h[:3] / h[3]
            if not np.isfinite(point).all() or not .15 <= point[2] <= self.max_depth_m:
                continue
            left_projection, right_projection = self.pl @ np.r_[point, 1], self.pr @ np.r_[point, 1]
            if left_projection[2] <= 0 or right_projection[2] <= 0:
                continue
            if max(np.linalg.norm(left_projection[:2] / left_projection[2] - corners[index]),
                   np.linalg.norm(right_projection[:2] / right_projection[2] - tracked[index])) > 1.5:
                continue
            points[int(index)] = point
        return points

    def motion(self, reference, frame, intrinsic, name=''):
        """PnP from the reference's 3D corners to their KLT tracks in `frame`.

        Returns objects, pixels, reference corner indices, T_frame_reference, inlier mask, errors.
        """
        indices = np.array(sorted(reference['points']), int)
        tracked, valid = track(reference['image'], frame['image'], reference['corners'][indices])
        if valid.sum() < 20:
            raise RuntimeError(f'{name}: {int(valid.sum())} usable 3D-2D tracks (need 20)')
        used = indices[valid]
        objects = [reference['points'][i] for i in used]
        transform, mask, errors = estimate_motion(objects, tracked[valid], intrinsic)
        if mask.sum() < 20 or mask.mean() < .4:
            raise RuntimeError(f'{name}: {int(mask.sum())}/{len(mask)} pose inliers; need 20 and 40%')
        return objects, tracked[valid], used, transform, mask, errors
