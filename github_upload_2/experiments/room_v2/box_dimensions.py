"""Measure the reconstructed box against the tape (18.5 in wide, 19 in tall, 9.5 in deep).

The box position comes from where recording frame --frame sees the box (--roi) in the mesh. Axes: `up` is
the normal of the box top, `n1` the normal of its largest side face, `n2` the remaining direction. Surface
points are grouped by the direction their triangle faces; for each direction the position of the densest
1 cm slab is taken as that face, and its vertical and lateral extent is reported. The box underside is
never seen (it stands on a chair). A cross-section image with the tape rectangle is written next to the JSON."""
import argparse, json
import numpy as np
from common import *

TAPE = dict(long_side_m=18.5 * .0254, height_m=19 * .0254, short_side_m=9.5 * .0254)


def slab(values, lo=-.6, hi=.6, step=.01, min_points=150):
    """Centre of the densest slab and the number of points in it; None when too few points."""
    if len(values) < min_points: return None, 0
    hist, edges = np.histogram(values, bins=np.arange(lo, hi + step, step)); k = int(np.argmax(hist))
    sel = values[(values >= edges[max(k - 1, 0)]) & (values <= edges[min(k + 2, len(edges) - 1)])]
    return float(np.median(sel)), int(len(sel))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--surface-dir', required=True, type=Path); p.add_argument('--frame', type=int, default=181)
    p.add_argument('--roi', default='330,120,480,300', help='x0,y0,x1,y1 of box pixels in that frame (new rectification)')
    p.add_argument('--radius', type=float, default=.42); p.add_argument('--old-rectification', action='store_true',
                   help='The surface was built with results/ninja_room_scan/box_calibration; rotate its cameras into the new rectified frame')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    cal = OUT / 'box/calibration_field_box'; s = open_session(BOX, cal); poses = load_surface(a.surface_dir)
    mesh = o3d.io.read_triangle_mesh(str(a.surface_dir / 'mesh.ply')); mesh.compute_triangle_normals(); view = MeshView(mesh)
    near = min(poses, key=lambda i: abs(i - a.frame)); pose = poses[near].copy()
    if a.old_rectification:
        old = json.loads((OLD / 'box_calibration/stereo_calibration.json').read_text()); new = json.loads((cal / 'stereo_calibration.json').read_text())
        pose[:3, :3] = pose[:3, :3] @ (np.array(old['R_rect_left']) @ np.array(new['R_rect_left']).T)
    _, depth = view.render(s.intrinsic, pose)
    x0, y0, x1, y1 = map(int, a.roi.split(',')); k = s.intrinsic
    v, u = np.mgrid[y0:y1, x0:x1]; z = depth[v, u]; ok = np.isfinite(z)
    cam = np.c_[(u[ok] - k[0, 2]) * z[ok] / k[0, 0], (v[ok] - k[1, 2]) * z[ok] / k[1, 1], z[ok]]
    surface = np.median(cam, axis=0); centre = pose[:3, :3] @ (surface * (1 + .12 / surface[2])) + pose[:3, 3]
    o3d.utility.random.seed(0)
    sample = mesh.sample_points_uniformly(800000, use_triangle_normal=True)
    pts, nrm = np.asarray(sample.points), np.asarray(sample.normals); keep = np.linalg.norm(pts - centre, axis=1) < a.radius
    pts, nrm = pts[keep] - centre, nrm[keep]
    cam_up = -np.mean([q[:3, 1] for q in poses.values()], axis=0); cam_up /= np.linalg.norm(cam_up)
    nrm = np.where((np.sum(nrm * pts, 1) < 0)[:, None] & (np.abs(nrm @ cam_up) < .5)[:, None], -nrm, nrm)  # side normals point away from the box centre
    def dominant(mask):
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[mask]))
        model, inl = cloud.segment_plane(.012, 3, 3000); n = np.array(model[:3]); return n / np.linalg.norm(n), len(inl)
    up, _ = dominant((np.abs(nrm @ cam_up) > .9) & (pts @ cam_up > 0)); up *= np.sign(up @ cam_up)
    n1, _ = dominant(np.abs(nrm @ up) < .25); n1 -= (n1 @ up) * up; n1 /= np.linalg.norm(n1); n2 = np.cross(up, n1)
    faces = {}
    for name, axis in (('n1', n1), ('n2', n2)):
        for sign in (+1, -1):
            sel = (nrm @ (sign * axis) > .9) & (sign * (pts @ axis) > 0)
            faces[f'{"+" if sign > 0 else "-"}{name}'] = slab(pts[sel] @ axis)
    extents = {}
    for name, axis, other in (('n1', n1, n2), ('n2', n2, n1)):
        for sign in (+1, -1):
            key = f'{"+" if sign > 0 else "-"}{name}'
            if faces[key][0] is None: continue
            on = (nrm @ (sign * axis) > .9) & (np.abs(pts @ axis - faces[key][0]) < .015)
            hh, ww = pts[on] @ up, pts[on] @ other
            extents[key] = dict(vertical_m=float(np.percentile(hh, 98) - np.percentile(hh, 2)), lateral_m=float(np.percentile(ww, 98) - np.percentile(ww, 2)),
                                bottom_m=float(np.percentile(hh, 2)), top_m=float(np.percentile(hh, 98)))
    horiz = np.abs(nrm @ up) > .9; h = pts[horiz] @ up
    top = slab(h[h > 0]); seat = slab(h[h < (top[0] or 0) - .25]) if top[0] is not None else (None, 0)
    def span(p, m): return None if p[0] is None or m[0] is None else float(p[0] - m[0])
    d1, d2 = span(faces['+n1'], faces['-n1']), span(faces['+n2'], faces['-n2'])
    report = dict(surface=str(a.surface_dir), frame=near, tape=TAPE, face_positions_m={k: v[0] for k, v in faces.items()},
                  face_support_points={k: v[1] for k, v in faces.items()}, face_extents=extents, top_m=top[0], seat_m=seat[0],
                  extent_along_largest_face_normal_m=d1, extent_across_m=d2, height_top_to_seat_m=span(top, seat),
                  angle_top_to_largest_side_deg=float(np.degrees(np.arccos(np.clip(abs(dominant(np.abs(nrm @ up) < .25)[0] @ up), 0, 1)))))
    report['note'] = ('Face positions are the densest 1 cm slab per direction. A face that was barely observed, or a chair part standing '
                      'against the box, can take the place of a box face; read the numbers together with the cross-section image.')
    print(json.dumps({k: v for k, v in report.items() if k not in ('surface', 'tape')}, indent=1))
    if a.output:
        a.output.write_text(json.dumps(report, indent=2) + '\n')
        # horizontal cross-section through the middle of the box, 1 px = 2 mm, with a 18.5 x 9.5 in rectangle for scale
        import cv2
        mid = (top[0] or .2) - .24; band = np.abs(pts @ up - mid) < .08
        img = np.full((500, 500, 3), 255, np.uint8); xy = np.c_[pts[band] @ n2, pts[band] @ n1]
        px = np.rint(250 + xy / .002).astype(int); ok = (px >= 0).all(1) & (px < 500).all(1)
        img[px[ok, 1], px[ok, 0]] = (60, 60, 60)
        cx = np.rint(250 + np.array([np.mean([v for k, v in report['face_positions_m'].items() if 'n2' in k and v is not None] or [0]),
                                     np.mean([v for k, v in report['face_positions_m'].items() if 'n1' in k and v is not None] or [0])]) / .002).astype(int)
        w, d = int(TAPE['long_side_m'] / .004), int(TAPE['short_side_m'] / .004)
        cv2.rectangle(img, (int(cx[0]) - w, int(cx[1]) - d), (int(cx[0]) + w, int(cx[1]) + d), (40, 40, 220), 2)
        cv2.line(img, (20, 480), (70, 480), (0, 0, 0), 2); cv2.putText(img, '10 cm', (20, 472), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, 'slice 16 cm thick at mid-height; red = tape 18.5 x 9.5 in', (10, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(a.output.with_suffix('.png')), img)


if __name__ == '__main__':
    main()
