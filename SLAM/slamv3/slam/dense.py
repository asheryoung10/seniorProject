"""Dense stereo depth (SGBM) and the dense point cloud.

Depth: semi-global matching on the rectified pair (CLAHE, slight blur, half resolution by default), a left-right
consistency check and removal of depth edges ("flying pixels"). This rig's right camera sits on the -X side, so the
signed disparity u_left - u_right is negative; SGBM only searches positive disparities, so both images are mirrored
for matching and the result mirrored back. Signed geometry everywhere, no abs(disparity).

Cloud: every posed frame is back-projected from its own depth. A point is kept when the depth maps of nearby posed
frames (in time) agree with it: it must project into at least `min_agree` of them and land within the stereo depth
tolerance. Nearby frames share almost the same pose error, so this removes stereo mismatches without requiring the
whole recording to line up to the centimetre. Kept points are averaged into `voxel_m` cells.
Depth maps are computed in a sliding window, so memory stays small however long the recording is.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import cv2
import numpy as np

from ..config import DenseParams


class DenseStereo:
    def __init__(self, rectifier, params: DenseParams):
        self.p = params
        self.valid = (rectifier.valid_left, rectifier.valid_right)
        self.signed_fb = -float(rectifier.P_right[0, 3])       # disparity u_l - u_r = signed_fb / Z
        self.fb = abs(self.signed_fb)
        self.mirror = rectifier.P_right[0, 3] > 0               # right camera on -X: disparities are negative
        self.K = rectifier.K
        nd = int(np.ceil(params.num_disparities * params.scale / 16) * 16)
        b = params.block_size
        self.matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=b, P1=8 * b * b, P2=32 * b * b,
                                             uniquenessRatio=params.uniqueness, speckleWindowSize=100, speckleRange=2,
                                             disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_HH)
        self.clahe = cv2.createCLAHE(params.clahe_clip, (8, 8)) if params.clahe_clip > 0 else None

    def _prep(self, image):
        if self.clahe is not None:
            image = self.clahe.apply(image)
        if self.p.blur_sigma:
            image = cv2.GaussianBlur(image, (0, 0), self.p.blur_sigma)
        if self.p.scale != 1:
            image = cv2.resize(image, None, fx=self.p.scale, fy=self.p.scale, interpolation=cv2.INTER_AREA)
        return image

    def _disparity(self, reference, other, mirror):
        if mirror:
            reference, other = cv2.flip(reference, 1), cv2.flip(other, 1)
        d = self.matcher.compute(reference, other).astype(np.float32) / 16
        if mirror:
            d = cv2.flip(d, 1)
        d[d <= 0] = np.nan
        if self.p.scale != 1:
            h, w = self.valid[0].shape
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST) / self.p.scale
        return d

    def depth(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Depth (m) along the rectified left camera's axis, NaN where invalid."""
        p = self.p
        l, r = self._prep(left), self._prep(right)
        with np.errstate(divide='ignore', invalid='ignore'):
            forward = self.fb / self._disparity(l, r, self.mirror)
            reverse = self.fb / self._disparity(r, l, not self.mirror)
        forward[~self.valid[0] | (forward < p.min_depth_m) | (forward > p.max_depth_m)] = np.nan
        reverse[~self.valid[1] | (reverse < p.min_depth_m) | (reverse > p.max_depth_m)] = np.nan
        if p.lr_check_px:
            forward = consistent_depth(forward, reverse, self.signed_fb, p.lr_check_px)
        if p.edge_relative:
            forward = remove_depth_edges(forward, p.edge_relative)
        return forward


def consistent_depth(left: np.ndarray, right: np.ndarray, signed_fb: float, tolerance_px: float) -> np.ndarray:
    """Keep left depth samples whose reverse disparity at the matching right pixel agrees."""
    rows, cols = np.nonzero(np.isfinite(left) & (left > 0))
    disparity = signed_fb / left[rows, cols]
    other = np.rint(cols - disparity).astype(int)
    inside = (other >= 0) & (other < right.shape[1])
    rows, cols, other, disparity = rows[inside], cols[inside], other[inside], disparity[inside]
    reverse = right[rows, other]
    ok = np.isfinite(reverse) & (reverse > 0)
    residual = np.full_like(disparity, np.inf)
    residual[ok] = np.abs(disparity[ok] - signed_fb / reverse[ok])
    keep = residual <= tolerance_px
    out = np.full_like(left, np.nan)
    out[rows[keep], cols[keep]] = left[rows[keep], cols[keep]]
    return out


def remove_depth_edges(depth: np.ndarray, relative: float = 0.05) -> np.ndarray:
    valid = np.isfinite(depth)
    kernel = np.ones((3, 3), np.uint8)
    high = cv2.dilate(np.where(valid, depth, 0).astype(np.float32), kernel)
    low = cv2.erode(np.where(valid, depth, 1e6).astype(np.float32), kernel)
    out = depth.copy()
    with np.errstate(invalid='ignore'):
        out[(high - low) > relative * depth] = np.nan
    return out


def colorize_depth(depth: np.ndarray, near: float = 0.3, far: float = 6.0) -> np.ndarray:
    """Inverse-depth TURBO colours (near = red), black where invalid. Returns BGR."""
    inv = (1 / np.where(np.isfinite(depth), depth, np.inf) - 1 / far) / (1 / near - 1 / far)
    out = cv2.applyColorMap((255 * np.clip(inv, 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[~np.isfinite(depth)] = 0
    return out


def build_cloud(recording, rectifier, frames: list[int], poses: dict[int, np.ndarray], params: DenseParams,
                progress: Callable[[float, str], None], cancel: Callable[[], bool],
                on_frame: Callable[[int, np.ndarray, np.ndarray], None] | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Agreement-filtered dense cloud of the given posed frames. Returns (xyz float32 (N,3), grey uint8 (N,), stats)."""
    from ..data import Cancelled
    stereo = DenseStereo(rectifier, params)
    K = rectifier.K
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    w, h = rectifier.size
    ids = sorted(frames)[::max(1, params.frame_step)]
    stride = 2 if params.scale <= .5 else 1
    v, u = np.mgrid[stride // 2:h:stride, stride // 2:w:stride]
    clahe = cv2.createCLAHE(2.0, (8, 8))
    cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def depth_of(f):
        if f not in cache:
            l, r = rectifier.pair(*recording.pair(f))
            cache[f] = (stereo.depth(l, r).astype(np.float32), clahe.apply(l))
            while len(cache) > 2 * params.neighbours + 3:
                cache.popitem(last=False)
        return cache[f]

    keys_acc, vals_acc, kept = [], [], 0
    total = 0

    def reduce(keys, vals):
        uk, inv = np.unique(keys, return_inverse=True)
        out = np.zeros((len(uk), vals.shape[1]))
        np.add.at(out, inv.ravel(), vals)
        return uk, out

    for n, f in enumerate(ids):
        if cancel():
            raise Cancelled()
        neighbours = [g for g in ids[max(0, n - params.neighbours):n] + ids[n + 1:n + 1 + params.neighbours] if abs(g - f) <= params.max_id_gap]
        for g in neighbours + [f]:
            depth_of(g)
        depth, grey = depth_of(f)
        d = depth[v, u]
        ok = np.isfinite(d)
        z = d[ok]
        cam = np.c_[(u[ok] - cx) * z / fx, (v[ok] - cy) * z / fy, z]
        W = cam @ poses[f][:3, :3].T + poses[f][:3, 3]
        agree = np.zeros(len(W), np.int16)
        for g in neighbours:
            Q = (W - poses[g][:3, 3]) @ poses[g][:3, :3]
            zg = Q[:, 2]
            with np.errstate(divide='ignore', invalid='ignore'):
                ug = np.round(Q[:, 0] / zg * fx + cx)
                vg = np.round(Q[:, 1] / zg * fy + cy)
            inside = (zg > .2) & (ug >= 0) & (ug < w) & (vg >= 0) & (vg < h)
            dg = np.full(len(W), np.nan, np.float32)
            dg[inside] = cache[g][0][vg[inside].astype(int), ug[inside].astype(int)]
            tolerance = zg ** 2 * params.tol_px / stereo.fb + .01
            with np.errstate(invalid='ignore'):
                agree += np.abs(dg - zg) < tolerance
        keep = agree >= params.min_agree
        total += len(W)
        kept += int(keep.sum())
        W = W[keep]
        g_ = grey[v[ok][keep], u[ok][keep]].astype(np.float64)
        key = np.floor(W / params.voxel_m).astype(np.int64)
        key = (key[:, 0] + 2 ** 20) * 2 ** 42 + (key[:, 1] + 2 ** 20) * 2 ** 21 + (key[:, 2] + 2 ** 20)
        keys_acc.append(key)
        vals_acc.append(np.c_[np.ones(len(W)), W, g_])
        if len(keys_acc) >= 40 or n == len(ids) - 1:
            uk, out = reduce(np.concatenate(keys_acc), np.concatenate(vals_acc))
            keys_acc, vals_acc = [uk], [out]
        if on_frame is not None:
            on_frame(f, depth, W)
        if n % 10 == 0 or n == len(ids) - 1:
            progress((n + 1) / len(ids), f'depth + agreement {n + 1}/{len(ids)}, kept {kept / max(total, 1):.0%} of samples')
    if not vals_acc or not len(vals_acc[0]):
        return np.empty((0, 3), np.float32), np.empty(0, np.uint8), dict(points=0, frames=len(ids))
    out = vals_acc[0]
    xyz = (out[:, 1:4] / out[:, :1]).astype(np.float32)
    grey = np.clip(out[:, 4] / out[:, 0] * 1.25, 0, 255).astype(np.uint8)
    return xyz, grey, dict(points=int(len(xyz)), frames=len(ids), samples=int(total), samples_kept=int(kept))
