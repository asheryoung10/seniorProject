"""Novel viewpoints from inside the room: a virtual camera at the middle of the camera path, 1.0 m above the
measured floor... (it is placed at the median camera height), turned in eight directions and tilted 15 deg down,
100 deg horizontal field of view. These views are not recording frames, so they test the 3D model itself.

    python3 experiments/room_v2/inside_views.py OUT.png "label=surface_dir" ... [--up-from STRUCTURE_DIR]"""
import sys, json
import cv2, numpy as np
from common import *
from fit_room_planes import gravity_from_normals


def main():
    out = Path(sys.argv[1]); specs = [s_.split('=', 1) for s_ in sys.argv[2:] if not s_.startswith('--')]
    rows = []
    for name, folder in specs:
        folder = Path(folder); mesh = o3d.io.read_triangle_mesh(str(folder / 'mesh.ply')); poses = load_surface(folder)
        cam_up = -np.mean([q[:3, 1] for q in poses.values()], axis=0); cam_up /= np.linalg.norm(cam_up)
        up = gravity_from_normals(mesh, cam_up); view = MeshView(mesh, 1.7)
        centre = np.median(np.array([q[:3, 3] for q in poses.values()]), 0)
        a1 = np.cross(up, [1., 0, 0]); a1 /= np.linalg.norm(a1); a2 = np.cross(up, a1)
        W, H = 420, 300; f = W / 2 / np.tan(np.radians(50)); k = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        tiles = []
        for ang in range(0, 360, 45):
            d = np.cos(np.radians(ang)) * a1 + np.sin(np.radians(ang)) * a2
            z = d * np.cos(np.radians(15)) - up * np.sin(np.radians(15)); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
            pose = np.eye(4); pose[:3, :3] = np.c_[x, y, z]; pose[:3, 3] = centre
            tiles.append(label(view.render(k, pose, (W, H))[0], f'{name}: {ang} deg', .45))
        rows.append(cv2.vconcat([cv2.hconcat(tiles[:4]), cv2.hconcat(tiles[4:])]))
    cv2.imwrite(str(out), cv2.vconcat(rows)); print(out)


if __name__ == '__main__':
    main()
