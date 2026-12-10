"""Shared helpers for the room_v2 experiments (read-only use of the existing src/ modules)."""
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
SRC = next((d for d in [PROJECT / 'src', *sorted(PROJECT.glob('*src'))] if (d / 'export_session.py').is_file()), PROJECT / 'src')  # 'src' or a renamed copy such as 'SLAM.v2.src'
sys.path.insert(0, str(SRC))

from export_session import ExportPlaybackSession  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from with_offset import right_image_corrector  # noqa: E402  (also patches ExportPlaybackSession.read_pair)

REC = Path.home() / 'Downloads/ninjaBoxRecording'
ROOM = REC / '(AROUND THE ROOM) November_09_2026_at_04_56_48_PM/stereo_export'
BOX = REC / '(AROUND THE BOX) November_09_2026_at_04_54_19_PM/stereo_export'
BOX_AGAIN = REC / '(AROUND THE BOX AGAIN) November_09_2026_at_04_52_23_PM/stereo_export'
FIXED = REC / '(GOOD LIGHTING FIXED DISTANCE) November_09_2026_at_05_14_06_PM/stereo_export'
BEDROOM = Path.home() / 'Downloads/(My bedroom better lighting) November_09_2026_at_05_23_03_PM/stereo_export'
CAL_BED_OLD = PROJECT / 'results/bedroom_scan_20261109/scene_calibration'
OLD = PROJECT / 'results/ninja_room_scan'
OUT = PROJECT / 'results/ninja_room_scan_v2'
CAL_WIDE = OLD / 'room_wide'


def open_session(root, calibration=CAL_WIDE):
    """Rectified pairs with the calibration's disparity correction (if any) already applied to the right image."""
    return ExportPlaybackSession(root, calibration, confirm_camera_setup=True)


def frame_index(session):
    return {int(lp.stem): i for i, (_, lp, _) in enumerate(session.pairs)}


def label(image, text, scale=.55):
    out = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    out = out.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (20, 20, 20), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 240), 1, cv2.LINE_AA)
    return out


# ---- depth pipeline with selectable matcher settings -------------------------------------
import json as _json

import open3d as o3d  # noqa: E402
from build_global_map import remove_depth_edges  # noqa: E402
from dense_depth import shift_right_image, rectified_valid_mask, colorize_depth  # noqa: E402
from run_room_surface import consistent_stereo_depth  # noqa: E402

BASE = dict(scale=1.0, blur=0.0, block=5, uniqueness=10, speckle=(100, 2), mode='3way', num_disp=80,
            lr_px=1.5, edge=.05, clahe=2.0, max_depth=6.0, min_depth=.3)


class Stereo:
    """SGBM depth for this rig (right camera on -X: images are mirrored for matching, as in
    src/dense_depth.py). `cfg` overrides BASE; BASE reproduces the settings of room_wide_coarse."""

    def __init__(self, session, calibration_dir, **cfg):
        self.cfg = {**BASE, **cfg}
        model = _json.loads((Path(calibration_dir) / 'stereo_calibration.json').read_text())
        self.shift = float(model.get('rectified_right_shift_px', 0.0))
        self.fb = abs(float(session.pr[0, 3]))
        self.signed_fb = -float(session.pr[0, 3])  # same sign convention as src/run_room_surface.py
        self.valid = [rectified_valid_mask(*m, session.size) for m in session.maps]
        c = self.cfg
        nd = int(np.ceil(c['num_disp'] * c['scale'] / 16) * 16)
        mode = dict(hh=cv2.STEREO_SGBM_MODE_HH, sgbm=cv2.STEREO_SGBM_MODE_SGBM)[c['mode']] if c['mode'] != '3way' else cv2.STEREO_SGBM_MODE_SGBM_3WAY
        b = c['block']
        self.matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=b, P1=8 * b * b, P2=32 * b * b,
                                             uniquenessRatio=c['uniqueness'], speckleWindowSize=c['speckle'][0],
                                             speckleRange=c['speckle'][1], disp12MaxDiff=1, mode=mode)
        self.clahe = cv2.createCLAHE(c['clahe'], (8, 8))

    def prep(self, image):
        c = self.cfg
        image = self.clahe.apply(image)
        if c['blur']:
            image = cv2.GaussianBlur(image, (0, 0), c['blur'])
        if c['scale'] != 1:
            image = cv2.resize(image, None, fx=c['scale'], fy=c['scale'], interpolation=cv2.INTER_AREA)
        return image

    def _disparity(self, reference, other, mirror):
        if mirror:
            reference, other = cv2.flip(reference, 1), cv2.flip(other, 1)
        d = self.matcher.compute(reference, other).astype(np.float32) / 16
        if mirror:
            d = cv2.flip(d, 1)
        d[d <= 0] = np.nan
        if self.cfg['scale'] != 1:
            d = cv2.resize(d, (self.valid[0].shape[1], self.valid[0].shape[0]), interpolation=cv2.INTER_NEAREST) / self.cfg['scale']
        return d

    def stages(self, left, right):
        """Depth after each stage: raw match, depth range, left-right check, edge filter."""
        c = self.cfg
        l, r = self.prep(left), self.prep(right)  # the session already applied the calibration's right-image correction
        with np.errstate(divide='ignore', invalid='ignore'):
            raw = self.fb / self._disparity(l, r, True)
            rev = self.fb / self._disparity(r, l, False)
        raw[~self.valid[0]] = np.nan
        rng = raw.copy(); rng[(rng < c['min_depth']) | (rng > c['max_depth'])] = np.nan
        rev[(rev < c['min_depth']) | (rev > c['max_depth']) | ~self.valid[1]] = np.nan
        lr = consistent_stereo_depth(rng, rev, self.signed_fb, c['lr_px']) if c['lr_px'] else rng
        edge = remove_depth_edges(lr, c['edge']) if c['edge'] else lr
        return dict(raw=raw, range=rng, lr=lr, final=edge)

    def depth(self, left, right):
        return self.stages(left, right)['final']


def load_surface(folder):
    folder = Path(folder)
    poses = np.loadtxt(folder / 'poses.txt', ndmin=2).reshape(-1, 3, 4)
    ids = np.loadtxt(folder / 'frame_ids.txt', dtype=int, ndmin=1)
    full = np.tile(np.eye(4), (len(poses), 1, 1)); full[:, :3] = poses
    return {int(i): p for i, p in zip(ids, full)}


class MeshView:
    """Software ray-cast renders of a mesh from a recording camera (no GUI/GPU context)."""

    def __init__(self, mesh_path, gain=1.0):
        self.gain = gain
        mesh = o3d.io.read_triangle_mesh(str(mesh_path)) if not isinstance(mesh_path, o3d.geometry.TriangleMesh) else mesh_path
        mesh.compute_vertex_normals()
        self.tri = np.asarray(mesh.triangles)
        self.col = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.full((len(mesh.vertices), 3), .7)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    def render(self, intrinsic, pose, size=(640, 400), shade=True):
        """(BGR uint8 image, depth along the optical axis with NaN = no surface)."""
        w, h = size
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(np.asarray(intrinsic, float)), o3d.core.Tensor(np.linalg.inv(pose)), w, h)
        hit = self.scene.cast_rays(rays)
        t = hit['t_hit'].numpy(); ok = np.isfinite(t)
        direction = rays.numpy()[..., 3:]
        depth = np.where(ok, t * (direction @ pose[:3, 2]), np.nan)
        prim = np.where(ok, hit['primitive_ids'].numpy(), 0).astype(np.int64)
        uv = hit['primitive_uvs'].numpy()
        tri = self.tri[prim]
        colour = (self.col[tri[..., 0]] * (1 - uv[..., :1] - uv[..., 1:]) + self.col[tri[..., 1]] * uv[..., :1]
                  + self.col[tri[..., 2]] * uv[..., 1:])
        if shade:
            n = hit['primitive_normals'].numpy()
            lambert = np.abs(np.sum(n * direction, -1)) / np.maximum(np.linalg.norm(direction, axis=-1), 1e-9)
            colour = colour * (.45 + .55 * lambert[..., None])
        colour = colour * self.gain
        image = (255 * np.clip(colour, 0, 1)).astype(np.uint8)[..., ::-1].copy()
        image[~ok] = (26, 18, 14)
        return image, depth
