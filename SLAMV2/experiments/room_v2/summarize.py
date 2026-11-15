"""Collect the numbers behind the README into results/ninja_room_scan_v2/experiment_summary.json."""
import json
import numpy as np
from common import *
from fuse_room import mesh_stats
def loop(folder):
    d = json.loads((folder / 'loop_closure/summary.json').read_text()); v = json.loads((folder / 'summary.json').read_text())
    return dict(vo_posed_frames=v['posed_frames'], vo_segments=[[x['first_frame'], x['last_frame']] for x in v['segments']],
                loops=d['loops'], posed_after_loops=d['posed_frames_total'], largest_component=max(c['posed_frames'] for c in d['components']),
                loop_error_before=d['loop_error_before'], loop_error_after=d['loop_error_after'])
def cross(name):
    a = np.load(OUT / 'diagnosis' / name); r = np.abs(a[:, 4]); rel = r / a[:, 5]
    return dict(samples=int(len(a)), median_abs_disparity_px=float(np.median(r)), median_relative_depth=float(np.median(rel)), within_4_percent=float(np.mean(rel < .04)))
out = dict(
    poses={'existing (room_klt_wide)': loop(OLD / 'room_klt_wide'), 'constant offset': loop(OUT / 'room_klt_offset'), 'bias field': loop(OUT / 'room_klt_field')},
    cross_view_depth_agreement_6_frames_apart_old_matcher={'existing': cross('cross_view_room_wide_A_gap6.npy'), 'constant offset': cross('cross_view_calibration_offset_A_gap6.npy'),
                                                            'bias field': cross('cross_view_calibration_field_A_gap6.npy')},
    fusion={})
old = o3d.io.read_triangle_mesh(str(OLD / 'room_wide_coarse/mesh.ply'))
out['fusion']['existing room_wide_coarse'] = dict(json.loads((OLD / 'room_wide_coarse/summary.json').read_text()), **mesh_stats(old),
                                                  caution='areas are in the inflated scale of the old calibration')
for folder in sorted((OUT / 'fusion').glob('F?_*')):
    if (folder / 'summary.json').exists() and 'photo' not in folder.name:
        d = json.loads((folder / 'summary.json').read_text())
        out['fusion'][folder.name] = {k: d[k] for k in ('matcher', 'disparity_offset_px', 'frames_fused', 'voxel_m', 'max_depth_m', 'min_weight', 'cross_view_agreement',
                                                      'median_valid_depth_fraction', 'mesh_triangles', 'surface_area_m2', 'components', 'area_in_largest_component',
                                                      'components_below_0p05_m2', 'area_in_components_below_0p05_m2')}
        out['fusion'][folder.name]['calibration'] = Path(d['calibration']).name
out['selected'] = 'F7_field_halfres_agree1 (photo-coloured copy in final/measured_mesh.ply)'
(OUT / 'experiment_summary.json').write_text(json.dumps(out, indent=2) + '\n')
for k, v in out['fusion'].items():
    print(f"{k:32s} tris {v['mesh_triangles']:7d}  area {v['surface_area_m2']:6.1f}  pieces {v['components']:4d}  largest {v['area_in_largest_component']:.0%}  valid depth {v['median_valid_depth_fraction']:.0%}")
for k, v in out['cross_view_depth_agreement_6_frames_apart_old_matcher'].items(): print(k, v)
