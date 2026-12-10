"""File formats round-trip, and rectification puts a 3D point on the same row in both images at the right disparity."""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from slamv3.calibration import Rectifier, StereoCalibration, discover_calibrations, row_check
from slamv3.config import FeatureParams, PipelineConfig
from slamv3.data import discover, load
from slamv3.viewer.ply import read_ply, write_ply

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]


def synthetic_calibration(shift=0.0):
    K = np.array([[500., 0, 320], [0, 500, 200], [0, 0, 1]])
    R = cv2.Rodrigues(np.array([0.01, -0.02, 0.005]))[0]
    return StereoCalibration((640, 400), K, np.zeros(5), K.copy(), np.zeros(5), R, np.array([-0.1, 0.002, 0.001]),
                             right_shift_px=shift, name='synthetic')


def test_ply_round_trip():
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(1000, 3)).astype(np.float32)
    grey = rng.integers(0, 255, 1000).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        write_ply(Path(d) / 'c.ply', xyz, grey)
        x2, c2 = read_ply(Path(d) / 'c.ply')
    assert np.allclose(x2, xyz)
    assert np.array_equal(np.asarray(c2).reshape(len(xyz), -1)[:, 0], grey)


def test_config_round_trip():
    cfg = PipelineConfig(features=FeatureParams(min_local_contrast=5.5, grid_cols=4, grid_rows=3), last_frame=99)
    cfg.loop.enabled = False
    again = PipelineConfig.from_dict(cfg.to_dict())
    assert again == cfg
    assert PipelineConfig.from_dict({'features': {'unknown_key': 1}}).features == FeatureParams()


def test_calibration_round_trip():
    cal = synthetic_calibration(3.5)
    with tempfile.TemporaryDirectory() as d:
        cal.save(Path(d) / 'c.json')
        again = StereoCalibration.load(Path(d) / 'c.json')
    for name in ('K_left', 'D_left', 'K_right', 'R', 'T', 'P_rect_left', 'P_rect_right'):
        assert np.allclose(getattr(cal, name), getattr(again, name)), name
    assert again.right_shift_px == 3.5 and again.name == 'synthetic'


def test_saved_calibrations_load():
    for path in (ROOT / 'calibrations').glob('*.json'):
        cal = StereoCalibration.load(path)
        assert cal.check() == [], (path.name, cal.check())


def test_rectified_rows_and_disparity():
    cal = synthetic_calibration()
    rect = Rectifier(cal)
    X = np.array([0.2, -0.1, 2.0])                       # point in the left camera, 2 m away
    pl = cv2.projectPoints(X[None], np.zeros(3), np.zeros(3), cal.K_left, cal.D_left)[0].ravel()
    pr = cv2.projectPoints(X[None], cv2.Rodrigues(cal.R)[0], cal.T, cal.K_right, cal.D_right)[0].ravel()
    ul = cv2.undistortPoints(pl.reshape(1, 1, 2), cal.K_left, cal.D_left, R=cal.R_rect_left, P=cal.P_rect_left).ravel()
    ur = cv2.undistortPoints(pr.reshape(1, 1, 2), cal.K_right, cal.D_right, R=cal.R_rect_right, P=cal.P_rect_right).ravel()
    assert abs(ul[1] - ur[1]) < 1e-6                      # same row
    h = cv2.triangulatePoints(rect.P_left, rect.P_right, ul.reshape(2, 1), ur.reshape(2, 1)).ravel()
    depth = (h[:3] / h[3])[2]
    expected = (cal.R_rect_left @ X)[2]
    assert abs(depth - expected) < 1e-6, (depth, expected)
    # the remap tables send a rectified pixel back to where that point is in the raw image
    x, y = int(round(ul[0])), int(round(ul[1]))
    mx, my = rect.maps[0][0][y, x], rect.maps[0][1][y, x]
    back = cv2.undistortPoints(np.float64([[[mx, my]]]), cal.K_left, cal.D_left, R=cal.R_rect_left, P=cal.P_rect_left).ravel()
    assert np.allclose(back, [x, y], atol=1e-3)


def test_workspace_calibrations_and_recording_alignment():
    cal_dir = WORKSPACE / 'calibrations'
    rec_dir = WORKSPACE / 'recordings'
    if not cal_dir.is_dir() or not rec_dir.is_dir():
        return
    cals = discover_calibrations(cal_dir)
    assert len(cals) >= 1
    cal = StereoCalibration.load(cals[0])
    assert cal.check() == []
    assert cal.camera_indices == (0, 1)
    recs = discover(rec_dir)
    assert len(recs) >= 1
    small = min(recs, key=lambda r: r.pairs)
    rec = load(small)
    assert rec.image_size == cal.image_size
    rc = row_check(cal, rec, [0, len(rec) // 2, len(rec) - 1])
    assert rc['ok'], rc
    assert rc['median_abs_dv_px'] < 1.2, rc
