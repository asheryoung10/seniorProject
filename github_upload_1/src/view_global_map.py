"""Interactive 3D view (Open3D) of a map written by build_global_map.py.

    python3 src/view_global_map.py --map-dir results/stereo_export_3_orbslam3/global_map

Layers (toggle in the scene panel): height-coloured points, intensity-coloured points,
camera path (white). The map is levelled with the estimated up direction as +Z.
Mouse: left-drag rotates, right-drag (or Ctrl+left) pans, wheel zooms.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--map-dir', required=True)
    parser.add_argument('--point-size', type=int, default=2)
    args = parser.parse_args()
    folder = Path(args.map_dir)
    summary = json.loads((folder / 'summary.json').read_text())
    height = o3d.io.read_point_cloud(str(folder / 'map_height.ply'))
    grey = o3d.io.read_point_cloud(str(folder / 'map_intensity.ply'))
    path = o3d.io.read_line_set(str(folder / 'camera_path.ply'))
    box = height.get_axis_aligned_bounding_box()
    centre, extent = box.get_center(), box.get_extent()
    span = float(max(extent[0], extent[1]))
    o3d.visualization.draw([
        dict(name='Map (height colours)', geometry=height),
        dict(name='Map (image intensity)', geometry=grey, is_visible=False),
        dict(name='Camera path', geometry=path)],
        title=f'{Path(summary["recording"]).name} | {summary["pose_system"]}'
              + ('' if summary.get('ground_truth_available') else ' | no ground truth'),
        bg_color=(0, 0, 0, 1), show_skybox=False, show_ui=True, point_size=args.point_size, line_width=2,
        eye=centre + np.array([-.55 * span, -.75 * span, .75 * span]), lookat=centre, up=[0, 0, 1])


if __name__ == '__main__':
    main()
